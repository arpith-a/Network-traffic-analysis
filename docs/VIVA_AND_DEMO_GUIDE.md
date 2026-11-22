# Viva Defense & Live Demonstration Playbook

> **Project:** Intelligent Network Traffic Analysis and Intrusion Detection System (NTA & IDS)  
> **Course / Degree:** Undergraduate Engineering Capstone Project  
> **Target Audience:** Project Presenter, Faculty Mentors, and External Viva Examiners  
> **Repository:** `network-traffic-analyzer`  
> **Companion Academic Report:** [docs/FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md)  
> **Companion Architecture Guide:** [docs/ARCHITECTURE.md](ARCHITECTURE.md)  

---

## Quick-Reference Numbers Card (Memorize Before Viva)

Print or review this table 10 minutes before entering the viva room:

| Metric / Dimension | Verified Empirical Value | Context & Significance |
|:---|:---:|:---|
| **Clean Dataset Size** | **2,499,434 flows** | 2,096,484 Benign (83.88%), 402,950 Attack (16.12%) |
| **Leakage Split Strategy** | **Chronological + 120s Purge** | Prevents train/test leakage; eliminates the "Bot Illusion" |
| **Full RF (70 Features)** | **99.25% F1, 99.74% ROC-AUC** | Acc 99.74%, Prec 99.54%, Rec 98.97%, FPR 0.10% (thresh 0.25) |
| **Live RF (20 Features)** | **97.26% F1, 99.57% ROC-AUC** | Acc 99.05%, Prec 99.41%, Rec 95.20%, FPR 0.12% (thresh 0.50) |
| **Feature Reduction Impact** | **-71.4% Features, +18.3% Speed** | From 70 down to 20 live features; F1 delta only -1.99% |
| **Scoring Throughput** | **330,870 flows/sec (Live RF)** | 279,780 fl/s (70f RF), 320,000 fl/s (DT), 77,974 fl/s (iForest) |
| **Threshold Calibration** | **0.25 vs 0.50 (70f RF)** | Cuts False Negatives from 1,440 to 656 (-54.4%) at 0.10% FPR |
| **Isolation Forest Value** | **66.7% Infil, 100% Heartbleed** | Catches ultra-rare zero-day attacks where supervised RF had 0% |
| **Zero-Day Friday Generalization** | **605,190 Friday Test Flows** | Live RF: 63.35% DDoS recall, 0.38% PortScan (rules give 100%) |
| **Alert Fatigue Reduction** | **92.19% Alert Reduction** | `lab_simulation.pcap`: 64 raw alerts collapsed to 5 incidents |
| **PCAP Replay Throughput** | **1,373.2 pkts/s, 53.5 fl/s** | End-to-end replay, flow building, hybrid scoring, and DB persist |
| **Processing Detection Latency**| **1.58 ms per flow** | Event-time campaign alert trigger: 3.00 seconds |
| **Peak Memory Footprint (RSS)**| **311.4 MB** | Measured during full multi-scenario PCAP replay |
| **Automated Test Suite** | **124/124 Tests Passing (100%)** | 0 failures, 0 warnings across unit, integration, and E2E |

---

## 1. 5-Minute Live Demonstration Script (Step-by-Step)

This script is designed for a crisp, confident 5-minute presentation in front of the examination panel.

### Step 0: Terminal Pre-flight (15 Seconds)

Open your terminal in the `network-traffic-analyzer` directory and run the one-command orchestrator:

```powershell
# Windows PowerShell (Recommended one-command launcher)
.\.venv\Scripts\python.exe scripts/run_demo.py
```

```bash
# Linux / macOS
.venv/bin/python scripts/run_demo.py
```

**What Happens Behind the Scenes:**
1. Validates all 4 ML models, 20-feature live contracts, and `data/samples/lab_simulation.pcap`.
2. Replays 2,872 packets into 112 bidirectional 5-tuple flows through the Hybrid Detection Engine and Bottleneck Analyzer.
3. Collapses 64 raw security detections into 5 deduplicated incidents in SQLite (`data/processed/nta_telemetry.db`) using WAL mode.
4. Generates fresh HTML, 5-page landscape PDF, and CSV reports in `data/processed/demo_reports/`.
5. Prints the presenter cheat sheet banner and launches Streamlit at `http://localhost:8501`.

---

### Step 1: Mode 2 — PCAP Replay & Hybrid IDS Walkthrough (90 Seconds)

In your browser (`http://localhost:8501`):

1. **Select Workspace Mode:** On the left sidebar, ensure **"PCAP Replay & Hybrid IDS"** is selected.
   - Point to the data source indicator: `data/samples/demo_capture.pcap` or `data/samples/lab_simulation.pcap`.
   - Highlight that this runs **cross-platform with zero administrator privileges and zero external driver requirements** (unlike raw packet sniffers that require Npcap or root).
2. **Tab 1: 📊 Overview**:
   - Point out the KPI cards: Total Flows (112), Attacks Detected, Normal/Benign, and High-Risk counts.
   - Show the Threat Severity breakdown pie chart (CRITICAL, HIGH, MEDIUM, LOW, BENIGN).
3. **Tab 2: 🌐 Traffic Analysis**:
   - Show the **Transport Protocol Distribution Donut Chart** (TCP 88%, UDP 8%, ICMP 4%).
   - Show the **Packet Size Distribution Histogram**: Point out the sharp bimodal distribution—small 54–66 byte TCP handshakes and the massive 1400-byte frame spike caused by the Bandwidth Hog attack.

> **Presenter Script (What to Say):**  
> *"Distinguished examiners, here we replay 2,872 synthesized raw network frames. The system dissects Ethernet, IP, and TCP headers in real time, assembling them into bidirectional 5-tuple flows. Notice the bimodal packet size histogram: the spike at 1400 bytes reveals an active data exfiltration or bandwidth saturation campaign."*

---

### Step 2: Tab 3 — ⚡ Network Bottleneck Diagnostics (60 Seconds)

Click **Tab 3 ("⚡ Bottlenecks")**:

1. **Link Bandwidth Utilization Chart**:
   - Point to the red horizontal dashed line marking the **70% link capacity threshold**.
   - Show the 4 consecutive 10-second windows where bandwidth utilization reaches **78.3%**, triggering a `[HIGH] SUSTAINED_HIGH_UTILIZATION` alert.
2. **Packet Inter-Arrival Jitter Chart**:
   - Point to the red dashed line marking the **50 ms jitter threshold**.
   - Point to the measured **57.4–68.4 ms jitter**, triggering a `[MEDIUM] HIGH_JITTER` alert.
3. **TCP Retransmissions & Host Dominance Cards**:
   - Show **40 duplicate TCP sequence retransmissions** (6.2% packet loss rate).
   - Show that **Host 192.168.10.88 consumed 99.8% of total network bytes**, triggering `HOST_BANDWIDTH_DOMINANCE`.

> **Presenter Script (What to Say):**  
> *"Traditional IDSs only inspect signatures. Our platform incorporates a dedicated network performance engine tracking all four roadmap bottleneck indicators: sustained link saturation, TCP retransmissions, latency jitter, and single-host dominance. All four conditions were caught and diagnosed automatically."*

---

### Step 3: Tab 4 — 🚨 Security Feed & Deduplication (60 Seconds)

Click **Tab 4 ("🚨 Security Feed")**:

1. **Deduplicated Incidents Table**:
   - Point to the alert counter: **64 raw security detections collapsed into 5 concise deduplicated incidents**.
   - Explain the 92.19% alert fatigue reduction:
     - 21 SYN Flood flows collapsed into 1 incident with `count=21`, severity `CRITICAL`.
     - 11 Port Scan flows collapsed into 1 incident with `count=11`, severity `HIGH`.
     - 1 Suspicious Backdoor Probe to Port 4444 (`MEDIUM`).
     - 1 Telnet plaintext attempt to Port 23 (`MEDIUM`).
     - 1 Isolation Forest statistical outlier on high-throughput iperf3 flow (`MEDIUM`).
2. **Interactive Flow Explorer**:
   - Type `4444` into the destination port search box to filter down to the C2 backdoor connection immediately.

> **Presenter Script (What to Say):**  
> *"In a real SOC, 64 alerts flashing per minute causes catastrophic alert fatigue. Our stateful AlertManager maintains an event-time sliding window that aggregates burst occurrences by 5-tuple key. The security analyst sees 5 actionable campaign incidents rather than 64 raw alerts."*

---

### Step 4: Tab 5 & Reports — 🧠 Model Performance & Export (60 Seconds)

Click **Tab 5 ("🧠 Model Performance")**:

1. **Master 4-Model Benchmark Matrix**:
   - Compare Decision Tree (98.79% F1), Full 70f RF (99.25% F1), Live 20f RF (97.26% F1), and Live Isolation Forest (49.72% F1).
2. **Multi-Model ROC Curve**:
   - Point to the embedded ROC curves: Full RF (AUC 0.9974) and Live RF (AUC 0.9957) hug the top-left axis.
3. **Download Fresh Reports**:
   - Click **"Download PDF Report"** or open `data/processed/demo_reports/live_demo_report.pdf`.
   - Show the 5-page landscape PDF: Page 1 (Executive KPIs), Page 2 (Traffic Distributions), Page 3 (Bottlenecks), Page 4 (Security Alerts), Page 5 (ML Benchmarks).

---

### Step 5: Mode 1 — CSV Flow Analysis Threshold Calibration (30 Seconds)

Switch to **Mode 1 ("CSV Flow Analysis")** on the left sidebar:

1. Use the pre-loaded unseen test sample (`sample_unseen_flows.csv`).
2. Adjust the **Decision Threshold Slider** from `0.50` down to `0.25`:
   - Point out how False Negatives decrease from 1,440 down to 656 (-54.4%), while False Positive Rate remains tightly controlled at 0.10%.

---

### Backup Recording Checklist (In Case of Projector / Hardware Glitch)

Always prepare a screen-recorded fallback video before your viva:

1. **Tools:** Use Windows Game Bar (`Win + Alt + R`) or OBS Studio (1080p, 60 fps).
2. **Duration:** Exactly 3 minutes.
3. **Sequence to Record:**
   - [0:00 - 0:30] Terminal running `python scripts/run_demo.py` and printing the cheat sheet banner.
   - [0:30 - 1:15] Streamlit Dashboard: Mode 2 Overview, Traffic Donut, and Packet Size Spike.
   - [1:15 - 1:55] Tab 3 Bottlenecks: Link utilization threshold and jitter charts.
   - [1:55 - 2:30] Tab 4 Security Feed: Deduplicated alerts table and port search.
   - [2:30 - 3:00] Opening `live_demo_report.pdf` showing the 5-page generated report.
4. **Storage:** Keep `demo_backup_video.mp4` on your Desktop and on a USB drive.

---

## 2. 12 High-Probability Examiner Viva Questions & Model Answers

### Q1: Why did you choose Random Forest over Deep Learning (MLP/LSTM/CNN) or SVM for tabular network flow IDS?
**Model Answer:**  
*"Network flow telemetry is tabular, heterogeneous, and un-normalized (combining microsecond durations, byte counts, and discrete port numbers). According to foundational empirical studies by Shwartz-Ziv & Armon (2022) and Grinsztajn et al. (2022), tree ensembles consistently outperform deep learning on tabular data. Deep learning requires heavy normalization, is susceptible to feature scale distortions, and lacks interpretability. Furthermore, Random Forest achieved an inference throughput of **330,870 flows/sec** (0.003 ms/flow), whereas deep networks require GPU acceleration or introduce millisecond latencies unsuitable for gigabit line rates. SVMs scale quadratically $O(N^2)$ with dataset size, making training on 2.5 million rows computationally intractable."*

---

### Q2: How does Isolation Forest work, and what did it detect that supervised Random Forest completely missed?
**Model Answer:**  
*"Isolation Forest is an unsupervised tree ensemble based on the principle that anomalies are 'few and different'. Random axis-aligned hyperplanes isolate anomalous points closer to the root of the tree, resulting in shorter average path lengths $h(x)$. Because it is trained strictly on **benign traffic**, it requires no attack labels and is inherently capable of detecting zero-day anomalies.*  
*In our benchmark, supervised Random Forest missed 100% of **Infiltration** and **Heartbleed** attacks because they had only 36 and 11 instances in the entire 2.5-million-row training set. Isolation Forest successfully detected **66.7% of Infiltration** (2 out of 3 flows) and **100% of Heartbleed** (11 out of 11 flows) as statistical outliers without ever having seen an attack label during training. Furthermore, on the Friday zero-day generalization test, Isolation Forest detected **2.30% of unseen Bot flows** where supervised RF detected 0.0%."*

---

### Q3: How are bidirectional 5-tuple flows built from raw Scapy packets, and how do you handle timeouts and single-packet flows?
**Model Answer:**  
*"A flow is defined by its bidirectional 5-tuple: `(Source IP, Destination IP, Source Port, Destination Port, Protocol)`. When a packet arrives, our `FlowBuilder` maps it to a canonical key by sorting IP-port pairs. This allows forward and backward packet sequences, inter-arrival times, and byte volumes to be accumulated in the same flow record.*  
*To manage memory and finalize flows, we implement three mechanisms:*  
1. *Immediate Teardown: TCP packets with `FIN` or `RST` flags retire the flow immediately.*  
2. *Idle Timeout (15 seconds): Inactivity gaps exceeding 15 seconds retire the flow.*  
3. *Active Timeout (120 seconds): Long-running flows (e.g., continuous video streams) are flushed to prevent unbounded buffer growth.*  
*Single-packet flows (such as TCP SYN scans or UDP DNS queries) are handled cleanly with zero division guards: flow duration is set to 0.0, inter-arrival statistics are recorded as 0.0, and backward metrics default to 0."*

---

### Q4: Why do Precision, Recall, and F1 matter much more than Accuracy in an IDS?
**Model Answer:**  
*"In network intrusion detection, the class distribution is severely imbalanced. In CIC-IDS2017, normal traffic accounts for **83.88%** of flows. A naive dummy classifier that labels every flow as BENIGN achieves **83.88% accuracy** while missing 100% of cyberattacks.*  
*In security operations, False Negatives (missed intrusions) mean active breaches, while False Positives cause alert fatigue. Therefore, we evaluate by F1-Score (harmonic mean of Precision and Recall) and PR-AUC.*  
*Furthermore, by calibrating the decision threshold of our 70-feature Random Forest from 0.50 down to **0.25**, we cut False Negatives from **1,440 down to 656** (a **54.4% reduction in breach risk**) while maintaining a False Positive Rate of only **0.10%** and an F1-score of **99.25%**."*

---

### Q5: How did you prevent data leakage on CIC-IDS2017, and what was the 'Bot Illusion'?
**Model Answer:**  
*"Many published papers use random `train_test_split` on CIC-IDS2017, which causes severe data leakage. Random splitting places flows from the exact same TCP session or attack campaign into both train and test sets, allowing models to cheat by memorizing ephemeral ports, IP addresses, or localized timestamps.*  
*We prevented leakage through three strict rules:*  
1. *Dropped all identity metadata (`Source IP`, `Dest IP`, `Source Port`, `Flow ID`, `Timestamp`).*  
2. *Implemented a **chronological split per (file, label) group**.*  
3. *Purged a **120-second time buffer** at split boundaries to prevent session overlap.*  
*Our ablation study proved that a random split yielded an apparently stellar **84.6% recall on Bot traffic**. However, on our leakage-safe chronological split, the exact same model achieved **0.0% recall on Bot traffic**. The random split was an illusion caused by session overlap."*

---

### Q6: Did your machine learning model simply memorize Destination Ports?
**Model Answer:**  
*"No. We conducted an explicit ablation study to verify this. We trained two models: one with `Destination Port` included, and one where `Destination Port` was completely stripped.*  
*The model with Destination Port achieved an F1 of **98.77%**, while the model without Destination Port achieved an F1 of **97.16%**—a minor delta of only **1.61%**. Top Gini importances were dominated by physical flow characteristics: `Packet Length Std` (12.3%), `Avg Packet Size` (9.8%), `Bwd Packet Length Mean` (8.4%), and `Fwd IAT Mean` (7.2%). This proves the model learns authentic traffic dynamics rather than port lookup tables."*

---

### Q7: Why did you reduce the feature set from 70 down to 20 live features, and what was the performance trade-off?
**Model Answer:**  
*"The original CICFlowMeter generates over 70 features. However, many require full bi-directional session completion or offline statistical aggregations that are impossible to compute at wire speed in a live sniffer.*  
*Through correlation pruning (threshold 0.95), Gini importance ranking, and hardware computability audits, we designed a **20-feature live contract** (forward/backward packet counts, length statistics, inter-arrival times, header lengths, and TCP flag counts).*  
*The trade-off was exceptionally favorable: reducing the feature space by **71.4%** (from 70 down to 20) increased scoring throughput by **+18.3%** (from 279,780 to **330,870 flows/sec**), while F1-score dropped by only **1.99%** (from 99.25% down to **97.26%**)."*

---

### Q8: Why did single-flow machine learning miss Port Scans and SYN Floods, and how did Phase 7 solve it?
**Model Answer:**  
*"Single-flow machine learning models inspect each flow in isolation. A horizontal port scan consists of single TCP SYN packets sent to multiple destination ports. Evaluated in isolation, a single SYN packet contains no payload and minimal flow duration, appearing statistically identical to a normal connection attempt or a dropped packet. In our Friday generalization test, supervised RF achieved only **0.38% recall on PortScan flows**.*  
*Phase 7 solved this by introducing stateful sliding-window heuristic detectors (`RuleDetectorEngine`). By tracking connection attempts over a 60-second sliding window, the rule engine detects when a single source IP probes $\ge 15$ distinct ports or generates $\ge 20$ unacknowledged SYNs, yielding **100% Port Scan and SYN Flood detection**."*

---

### Q9: How do you prevent alert fatigue and SQLite database lock contention?
**Model Answer:**  
*"We solved alert fatigue and database concurrency through two architectural innovations:*  
1. *Write-Ahead Logging (WAL Mode): We configure SQLite with `PRAGMA journal_mode=WAL` and `PRAGMA busy_timeout=5000`. This decouples readers from writers: the Streamlit dashboard can query telemetry continuously without blocking or being blocked by the packet capture ingestion engine.*  
2. *Event-Time Alert Deduplication: Our `AlertManager` hashes incoming alerts into a canonical key: `(src_ip, dst_ip, alert_type)`. If the same alert fires repeatedly within a 60-second cooldown window, the system suppresses duplicate alerts, increments an `occurrence_count`, tracks the maximum confidence score, and escalates severity if thresholds are crossed.*  
*On `lab_simulation.pcap`, this reduced **64 raw detections into 5 concise incidents**—a **92.19% reduction** in alert fatigue."*

---

### Q10: How does your system detect network bottlenecks?
**Model Answer:**  
*"Our bottleneck engine divides flow telemetry into rolling 10-second temporal windows and evaluates four distinct roadmap indicators:*  
1. *Sustained High Utilization: Flags when link bandwidth exceeds **70%** for $\ge 3$ consecutive windows.*  
2. *TCP Retransmissions: Tracks duplicate TCP sequence numbers; flags when retransmissions exceed 5 packets and constitute $> 5\%$ of window traffic.*  
3. *Latency Jitter: Computes the standard deviation of packet inter-arrival times; flags when jitter exceeds **50 ms**.*  
4. *Host Dominance: Flags when a single IP address consumes $> 60\%$ of total link volume with $> 10,000$ bytes transferred.*  
*In `lab_simulation.pcap`, all four indicators were triggered and correlated with the synthetic bandwidth hog."*

---

### Q11: Why did you choose Matplotlib PdfPages instead of WeasyPrint or ReportLab for PDF generation?
**Model Answer:**  
*"WeasyPrint requires external C runtime libraries (Cairo, Pango, GDK-PixBuf, libffi), which frequently fail to compile on Windows student laptops and enterprise machines lacking administrator rights. ReportLab's advanced features require commercial licenses or complex page-layout DSLs.*  
*By using `matplotlib.backends.backend_pdf.PdfPages`, our reporting engine runs with **zero new dependencies**, utilizing the existing Matplotlib and Python standard library. It renders publication-grade, vector-crisp, 5-page landscape reports with native figure embedding, headers, footers, and structured KPI tables that run identically on Windows, Linux, and macOS."*

---

### Q12: What are the honest limitations of your current system and your roadmap for future scope?
**Model Answer:**  
*"We maintain strict academic honesty regarding current limitations:*  
1. *Encrypted Payloads: Because our system operates on transport and network headers (5-tuple metadata), it does not perform deep packet inspection (DPI) on encrypted TLS payloads.*  
2. *Software Sniffer Overhead: Python Scapy is optimized for protocol flexibility rather than wire speed. In software, it processes ~1,400 packets/sec. In production, kernel-bypass engines like DPDK or eBPF/XDP would be required for 10 Gbps line rates.*  
3. *Single-Node SQLite: SQLite WAL mode is ideal for local workstations and edge appliances, but multi-sensor enterprise deployments would require distributed storage like PostgreSQL, ClickHouse, or Apache Kafka.*  
*These areas form our concrete roadmap for post-graduate research."*

---

## 3. Examiner Trap Warning: Common Pitfalls to Avoid

| Pitfall | What NOT to Say | What to Say Instead |
|:---|:---|:---|
| **Accuracy Claim** | *"Our model has 99.7% accuracy so it never misses an attack."* | *"Because the dataset is 83.9% benign, accuracy is misleading. We focus on our **99.25% F1-score** and our **0.10% False Positive Rate**."* |
| **Zero-Day Detection** | *"Supervised Random Forest can detect all zero-day attacks."* | *"Supervised RF relies on learned feature signatures and missed unseen PortScans (0.38% recall). That is why we built a **Hybrid Engine** fusing unsupervised Isolation Forest and stateful rules."* |
| **Live Wire Rates** | *"Our Python Scapy script can monitor a 10 Gbps enterprise link."* | *"Scapy is ideal for prototyping and lab analysis (~1,400 pkts/s). For 10 Gbps links, the same feature contract would be implemented in **eBPF/XDP** or **C/DPDK**."* |
| **Port Memorization** | *"The model predicts attacks by checking if the port is 80 or 443."* | *"Our ablation study proved that removing Destination Port resulted in only a **1.61% F1 delta**, proving the model learns genuine flow physics."* |

---

## 4. Emergency Troubleshooting (During Live Demo)

1. **Port 8501 Already in Use:**
   ```powershell
   .\.venv\Scripts\streamlit.exe run src/nta/dashboard/app.py --server.port 8502
   ```
2. **Npcap / Admin Warning on Live Sniff:**
   - Do NOT attempt to debug live network adapters during the presentation.
   - Switch immediately to **Mode 2 ("PCAP Replay & Hybrid IDS")** and replay `data/samples/lab_simulation.pcap`. Replay requires zero admin rights.
3. **Database Reset (Clean Slate):**
   ```powershell
   Remove-Item data\processed\nta_telemetry.db* -Force
   .\.venv\Scripts\python.exe scripts/run_demo.py --no-browser
   ```
4. **Projector Aspect Ratio Distortion:**
   - Zoom out browser to **80% or 90%** (`Ctrl + Minus`) to ensure the Streamlit sidebar and charts fit side-by-side.
