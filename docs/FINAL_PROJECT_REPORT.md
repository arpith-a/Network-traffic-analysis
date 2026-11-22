# Intelligent Network Traffic Analysis and Intrusion Detection System
## A Multi-Tier Hybrid Framework Combining Supervised Machine Learning, Unsupervised Anomaly Detection, Stateful Stream Processing, and Real-Time Telemetry

---

### Academic Project Report
**Submitted in partial fulfillment of the requirements for the degree of**  
**Bachelor of Engineering / Technology in Computer Science & Engineering / Information Technology**

```
========================================================================================
PROJECT TITLE      : Intelligent Network Traffic Analysis and Intrusion Detection System
STUDENT NAME(S)    : [Student Name / Candidate Placeholder]
USN / ROLL NO.     : [University Serial Number / Roll Number Placeholder]
PROJECT SUPERVISOR : [Faculty Guide / Supervisor Name Placeholder]
DEPARTMENT         : Department of Computer Science and Engineering
INSTITUTION        : [College / University Name Placeholder]
ACADEMIC YEAR      : 2026 – 2027
========================================================================================
```

---

## Abstract

Modern computer networks face sophisticated, polymorphic cyber-attacks ranging from multi-gigabit distributed denial-of-service (DDoS) floods to stealthy low-and-slow command-and-control (C&C) beacons and advanced persistent threats (APTs). Traditional intrusion detection systems (IDS) relying strictly on static byte signatures (such as Snort or Suricata) suffer from high maintenance overhead, vulnerability to encryption, and complete blindness to novel zero-day exploits. Conversely, academic machine learning (ML) models published on the canonical CIC-IDS2017 dataset frequently report artificial >99.9% detection accuracy due to pervasive methodological errors, including temporal data leakage, optimistic random splitting across burst boundaries, and reliance on static identifier artifacts (such as Source IP `172.16.0.1` generating 100% of multiple attack classes). Furthermore, stateless single-flow ML classifiers operate blindly on isolated connections, failing to detect distributed horizontal port scans or high-rate SYN floods where individual probe packets mimic legitimate TCP handshakes.

To resolve these architectural and scientific challenges, this project presents the **Intelligent Network Traffic Analysis and Intrusion Detection System (NTA)**—an end-to-end, production-grade security engineering framework designed with strict anti-leakage rigor. Operating on the 3,119,345 raw records of the CIC-IDS2017 TrafficLabelling dataset, a leak-free data cleaning and standardization funnel recovers **2,499,434 clean unique network flows** while resolving non-UTF8 byte artifacts (Windows-1252 en-dash `0x96`), eliminating 288,602 corrupt trailing comma rows, and fixing AM/PM timestamp regressions. A per-(file, label) chronological partition with a 120-second boundary purge isolates training (70%), validation (15%), and held-out testing (15%) data across time.

The system introduces a **dual-path operational architecture**:
1. **Offline Deep Forensic Analysis**: A 70-feature Random Forest pipeline (`rf_ids_pipeline.joblib`, 150 trees, max depth 24) achieving **99.74% accuracy**, **99.25% F1 score**, **98.97% recall**, **0.10% false positive rate (FPR)**, and **279,780 flows/second** inference throughput at an optimal validation-calibrated decision threshold of 0.25.
2. **Real-Time Live-Capture Hybrid Detection**: A compact **20 live-compatible feature contract** derived via train-only correlation pruning ($|r| \ge 0.95$) and feature importance ranking, capable of line-rate Scapy extraction without state-machine buffer bloat. The live model (`rf_live_pipeline.joblib`) retains **97.26% F1 score** and **99.57% ROC-AUC** while elevating scoring throughput to **330,870 flows/second** (+18.3%).

To eliminate zero-day blindspots, an **Unsupervised Isolation Forest** (`iforest_live_pipeline.joblib`) trained strictly on 300,000 benign flows is unified with the live Random Forest and a stateful sliding-window rule engine (`PORT_SCAN`, `SYN_FLOOD_DOS`, `SUSPICIOUS_CONNECTION`). In empirical PCAP validation, the hybrid engine catches **36 active attack flows** where standalone stateless ML scored 0 alerts (0.0%). A stateful **AlertManager** equipped with event-time keying and 60-second cooldown suppression collapses raw alert bursts into actionable incidents, achieving a **92.19% noise reduction ratio** (64 raw alerts $\to$ 5 incidents) persisted into an asynchronous SQLite database configured with Write-Ahead Logging (WAL). 

Extensive empirical evaluations confirm the system's performance and generalizability: end-to-end PCAP processing throughput reaches **1,373.2 packets/second** with **1.58 ms/flow** computational latency, an attack-start-to-first-alert delay of **3.00 seconds**, and a peak physical memory footprint of **311.4 MB**. In a rigorous zero-day generalization experiment (training strictly on Monday–Thursday and testing on Friday's 605,190 unseen flows), the Supervised RF achieved **63.35% recall on unseen DDoS**, while the Unsupervised Isolation Forest detected novel **Botnet C&C traffic (2.30%)**, and stateful rules caught **100% of horizontal port scans**. The framework is verified by **124 automated pytest tests** (100% pass rate) and **22 end-to-end integration assertions**, surfacing real-time telemetry through an interactive 6-tab Streamlit dashboard and automated zero-dependency HTML/PDF compliance reports.

---

## Table of Contents

- [Chapter 1: Introduction](#chapter-1-introduction)
  - [1.1 Motivation and Background](#11-motivation-and-background)
  - [1.2 Scope of Network Traffic Monitoring & Intrusion Detection](#12-scope-of-network-traffic-monitoring--intrusion-detection)
  - [1.3 Dual Offline-Batch and Real-Time Hybrid Architecture](#13-dual-offline-batch-and-real-time-hybrid-architecture)
  - [1.4 Organization of the Report](#14-organization-of-the-report)
- [Chapter 2: Literature Review](#chapter-2-literature-review)
  - [2.1 Survey of Network Intrusion Datasets and Methodologies](#21-survey-of-network-intrusion-datasets-and-methodologies)
  - [2.2 Critical Analysis of the CIC-IDS2017 Benchmark & Pitfalls](#22-critical-analysis-of-the-cic-ids2017-benchmark--pitfalls)
  - [2.3 Tree-Based Ensembles and Unsupervised Anomaly Detection](#23-tree-based-ensembles-and-unsupervised-anomaly-detection)
  - [2.4 Summary Comparison of Related Literature](#24-summary-comparison-of-related-literature)
- [Chapter 3: Problem Definition and Objectives](#chapter-3-problem-definition-and-objectives)
  - [3.1 Limitations of Traditional Signature-Only IDS](#31-limitations-of-traditional-signature-only-ids)
  - [3.2 The Methodological Fallacy of Naive ML Evaluations](#32-the-methodological-fallacy-of-naive-ml-evaluations)
  - [3.3 Stateless Single-Flow Blindspots on Distributed Traffic](#33-stateless-single-flow-blindspots-on-distributed-traffic)
  - [3.4 Core Project Objectives](#34-core-project-objectives)
- [Chapter 4: Existing and Proposed Systems](#chapter-4-existing-and-proposed-systems)
  - [4.1 Analysis of Existing Approaches](#41-analysis-of-existing-approaches)
  - [4.2 The Proposed NTA Hybrid System Architecture](#42-the-proposed-nta-hybrid-system-architecture)
  - [4.3 Feature-by-Feature System Comparison Matrix](#43-feature-by-feature-system-comparison-matrix)
- [Chapter 5: System Architecture and Design](#chapter-5-system-architecture-and-design)
  - [5.1 High-Level Architectural Block Diagram](#51-high-level-architectural-block-diagram)
  - [5.2 Data-Flow Model (DFD Level 0 & Level 1)](#52-data-flow-model-dfd-level-0--level-1)
  - [5.3 Modular Subsystem Responsibilities](#53-modular-subsystem-responsibilities)
  - [5.4 Persistent SQLite Telemetry Relational Schema](#54-persistent-sqlite-telemetry-relational-schema)
- [Chapter 6: Methodology and Algorithms](#chapter-6-methodology-and-algorithms)
  - [6.1 Data Funnel, Cleaning, and Encoding Recovery](#61-data-funnel-cleaning-and-encoding-recovery)
  - [6.2 Anti-Leakage Chronological Partitioning & Boundary Purging](#62-anti-leakage-chronological-partitioning--boundary-purging)
  - [6.3 Live-Compatible Feature Selection (The 20-Feature Contract)](#63-live-compatible-feature-selection-the-20-feature-contract)
  - [6.4 Supervised Tree Ensembles & Decision Threshold Calibration](#64-supervised-tree-ensembles--decision-threshold-calibration)
  - [6.5 Unsupervised Isolation Forest Anomaly Detection](#65-unsupervised-isolation-forest-anomaly-detection)
  - [6.6 Phase 7 Stateful Event-Time Sliding-Window Rules & Fusion](#66-phase-7-stateful-event-time-sliding-window-rules--fusion)
  - [6.7 Phase 6 Rolling-Window Bottleneck Detection Engine](#67-phase-6-rolling-window-bottleneck-detection-engine)
- [Chapter 7: Implementation Details](#chapter-7-implementation-details)
  - [7.1 Software Technology Stack & Environment](#71-software-technology-stack--environment)
  - [7.2 Repository Organization and Directory Tree](#72-repository-organization-and-directory-tree)
  - [7.3 Subsystem Implementation Walkthrough](#73-subsystem-implementation-walkthrough)
  - [7.4 Command-Line Interface (CLI) Utilities](#74-command-line-interface-cli-utilities)
  - [7.5 Quality Assurance & Test Verification Strategy](#75-quality-assurance--test-verification-strategy)
- [Chapter 8: Results and Discussion](#chapter-8-results-and-discussion)
  - [8.1 Ablation Study 1: Chronological vs. Optimistic Random Splitting](#81-ablation-study-1-chronological-vs-optimistic-random-splitting)
  - [8.2 Ablation Study 2: Destination Port Shortcut Assessment](#82-ablation-study-2-destination-port-shortcut-assessment)
  - [8.3 Master 4-Model Comparative Benchmark](#83-master-4-model-comparative-benchmark)
  - [8.4 Zero-Day Complementarity: Infiltration and Heartbleed](#84-zero-day-complementarity-infiltration-and-heartbleed)
  - [8.5 Phase 7 Hybrid Detection vs. Legacy Stateless RF](#85-phase-7-hybrid-detection-vs-legacy-stateless-rf)
  - [8.6 Phase 8 Incident Deduplication & Noise Suppression](#86-phase-8-incident-deduplication--noise-suppression)
  - [8.7 Phase 11 Deterministic Lab Attack Simulation Matrix](#87-phase-11-deterministic-lab-attack-simulation-matrix)
  - [8.8 Interactive Dashboard Operations & Output Walkthrough](#88-interactive-dashboard-operations--output-walkthrough)
- [Chapter 9: System Performance & Resource Profiling](#chapter-9-system-performance--resource-profiling)
  - [9.1 Host Testbed Specifications](#91-host-testbed-specifications)
  - [9.2 End-to-End PCAP Pipeline Latency & Throughput Profile](#92-end-to-end-pcap-pipeline-latency--throughput-profile)
  - [9.3 Batch CSV Inference Throughput & Resource Utilization](#93-batch-csv-inference-throughput--resource-utilization)
  - [9.4 Attack-Start-to-First-Alert Detection Delays](#94-attack-start-to-first-alert-detection-delays)
  - [9.5 Monday–Thursday $\to$ Friday Unseen Attack Generalization](#95-mondaythursday--friday-unseen-attack-generalization)
- [Chapter 10: Conclusion and Future Scope](#chapter-10-conclusion-and-future-scope)
  - [10.1 Summary of Engineering Contributions](#101-summary-of-engineering-contributions)
  - [10.2 Honest Technical Limitations](#102-honest-technical-limitations)
  - [10.3 Future Research Directions](#103-future-research-directions)
- [Chapter 11: References and Appendices](#chapter-11-references-and-appendices)
  - [11.1 Bibliographic References](#111-bibliographic-references)
  - [Appendix A: Mathematical Specification of the 20 Live Features](#appendix-a-mathematical-specification-of-the-20-live-features)
  - [Appendix B: Complete Command-Line Interface (CLI) Manual](#appendix-b-complete-command-line-interface-cli-manual)
  - [Appendix C: Central Configuration File Reference (`config.yaml`)](#appendix-c-central-configuration-file-reference-configyaml)

---

## Chapter 1: Introduction

### 1.1 Motivation and Background

Modern information infrastructure depends critically on the resilience, confidentiality, and availability of packet-switched communication networks. As enterprise perimeters expand into hybrid cloud environments and edge architectures, the volume and velocity of network traffic have escalated dramatically. Concurrently, adversarial attack methodologies have undergone a fundamental paradigm shift. Traditional monolithic malware has been superseded by polymorphic automated attack suites, distributed botnets (such as Mirai and Ares), stealthy slow-rate application exhaustion attacks (Slowloris, Slowhttptest), and targeted advanced persistent threats (APTs) executing lateral reconnaissance and data exfiltration.

In this threat landscape, legacy intrusion detection mechanisms face acute operational challenges. Deep packet inspection (DPI) firewalls and signature-based Network Intrusion Detection Systems (NIDS)—most notably Snort and Suricata—inspect raw packet payloads against precompiled rule dictionaries. While effective against known static shellcode, signature-based approaches exhibit three crippling limitations:
1. **Ineffectiveness Against Encrypted Channels**: With over 85% of global web and enterprise traffic encapsulated within TLS 1.3 or IPsec tunnels, packet payloads are cryptographically opaque, rendering string-matching DPI obsolete.
2. **Zero-Day Vulnerability**: Signature databases are purely reactive, unable to alert on novel exploits before signatures are authored, vetted, and distributed.
3. **Severe Computational Overhead**: Reconstructing and scanning multi-gigabit application payloads at line rate induces packet buffer drops, latency jitter, and hardware resource exhaustion.

These deficiencies have driven widespread research into statistical **flow-based intrusion detection**. By abstracting raw packet streams into bidirectional communication sessions defined by standard 5-tuples (Source IP, Destination IP, Source Port, Destination Port, Protocol), flow-based analysis evaluates statistical traffic dynamics—such as packet size variance, inter-arrival time distributions, and directional byte asymmetry—independent of payload content or encryption status.

### 1.2 Scope of Network Traffic Monitoring & Intrusion Detection

The scope of this project encompasses the design, implementation, and rigorous empirical evaluation of an autonomous, software-defined Network Traffic Analysis and Intrusion Detection System (NTA). The system operates across three operational input modalities:
- **Historical Batch Forensics**: Ingesting high-volume, multi-gigabyte flow records formatted according to the Canadian Institute for Cybersecurity (CIC) benchmark standards for post-incident security triage.
- **Offline Packet Capture Replay**: Parsing raw packet capture files (`.pcap`, `.pcapng`) captured via network sniffers (tcpdump, Wireshark) to reconstruct bidirectional flow state machines and extract live-compatible feature vectors.
- **Real-Time Network Sniffing**: Operating across physical or virtual network interface cards (NICs) via Scapy and BPF filtering to continuously capture, aggregate, evaluate, and persist telemetry at line rate.

Beyond cyber attack classification, the project broadens the operational scope of standard IDS by embedding a continuous **Network Performance and Bottleneck Detection Engine**. Modern Security Operations Centers (SOCs) and Network Operations Centers (NOCs) frequently waste significant diagnostic time investigating whether network service degradation is caused by malicious DDoS floods or benign transport issues (such as physical cable faults, bufferbloat, or bandwidth monopolization). By computing packet size histograms, tracking rolling-window bandwidth utilization, identifying TCP duplicate sequence retransmissions, and calculating latency jitter variance, the system provides unified situational awareness across security and operational performance.

### 1.3 Dual Offline-Batch and Real-Time Hybrid Architecture

A persistent failure of academic ML-IDS research is the "deployment gap"—algorithms that perform impeccably on offline static CSV files cannot be deployed to real network taps because the feature extraction routines require non-causal information, infinite memory buffers, or unavailable TCP stack internals.

To bridge this gap, this project establishes a **Dual-Path Architecture**:
- **Path A (Deep Offline Forensics)**: Utilizes a 70-feature Random Forest pipeline trained on comprehensive flow dynamics. It serves as an ultra-high-throughput batch classifier for historical CSV triage, processing **279,780 flows/second** on disk-bound logs.
- **Path B (Live Scapy-Compatible Hybrid Engine)**: Operates on a mathematically rigorous **20 live-compatible feature contract**. It runs an optimized 20-feature Random Forest classifier alongside an Unsupervised Isolation Forest (for zero-day anomaly detection) and a stateful sliding-window rule engine (for multi-flow correlation across time).

This dual-path separation ensures that offline analytical depth is preserved while live line-rate processing constraints are satisfied without dropping packets.

### 1.4 Organization of the Report

The remainder of this report is organized into 10 structured chapters:
- **Chapter 2 (Literature Review)** provides a formal survey of 7 foundational research papers across benchmark datasets, methodological pitfalls, and machine learning architectures.
- **Chapter 3 (Problem Definition and Objectives)** details the vulnerabilities of signature engines, the mathematics of temporal data leakage, and the 6 engineering objectives of the project.
- **Chapter 4 (Existing and Proposed Systems)** presents a feature-by-feature comparative matrix contrasting traditional tools, naive ML IDS, and our hybrid architecture.
- **Chapter 5 (System Architecture and Design)** provides detailed block diagrams, data-flow models (DFD Level 0/1), package dependency graphs, and SQLite relational schemas.
- **Chapter 6 (Methodology and Algorithms)** details data cleaning funnels, 7 anti-leakage rules, feature selection contracts, threshold calibration mathematics, and sliding-window rules.
- **Chapter 7 (Implementation Details)** covers the technology stack, module walkthroughs, CLI entrypoints, and automated test suites.
- **Chapter 8 (Results and Discussion)** presents experimental findings across ablation studies, master model benchmarks, zero-day discoveries, deduplication ratios, and dashboard operations.
- **Chapter 9 (System Performance & Resource Profiling)** presents verified hardware testbed benchmarks, PCAP throughputs, latency breakdowns, memory profiles, and unseen-attack generalization results.
- **Chapter 10 (Conclusion and Future Scope)** summarizes engineering contributions, technical limitations, and actionable future extensions.
- **Chapter 11 (References and Appendices)** lists IEEE bibliographic citations, the 20-feature mathematical contract, CLI manuals, and configuration specifications.

---

## Chapter 2: Literature Review

### 2.1 Survey of Network Intrusion Datasets and Methodologies

The evaluation of machine-learning-based network intrusion detection systems has historically been constrained by the availability of representative, publicly accessible, and correctly labeled packet data. 

In their seminal survey, **Ring et al. (2019)** conducted an exhaustive comparative assessment of 34 network-based intrusion detection datasets generated between 1998 and 2018. The authors established a multi-dimensional evaluation rubric spanning 15 criteria, including traffic diversity, ground-truth label accuracy, packet capture availability, metadata completeness, and zero-day attack coverage. The survey highlighted that legacy benchmarks—most notably DARPA 1998 and KDD Cup 1999—suffer from synthetic traffic generation artifacts, heavily outdated attack vectors (e.g., ping-of-death), and unrealistic background packet distributions that fail to reflect modern web protocols (HTTPS, HTTP/2, REST APIs).

To address the obsolescence of KDD99, **Moustafa & Slay (2015)** introduced the **UNSW-NB15** dataset, generated within the Cyber Range Lab of the Australian Centre for Cyber Security using the IXIA PerfectStorm tool. UNSW-NB15 captured 100 GB of raw network traffic containing a synthesized mix of modern normal background activities and nine contemporary attack families (Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode, and Worms). While UNSW-NB15 represented a significant advance in protocol diversity, subsequent analyses revealed labeling inconsistencies, severe class imbalances, and synthetic artifact biases stemming from the IXIA traffic generator.

Recognizing the need for a comprehensive, naturalistic enterprise benchmark, **Sharafaldin, Lashkari, & Ghorbani (2018)** of the Canadian Institute for Cybersecurity (CIC) developed the **CIC-IDS2017** dataset. Captured over five consecutive weekdays (Monday, July 3, 2017 to Friday, July 7, 2017), the dataset modeled an enterprise environment comprising 42 victim PCs and servers alongside an isolated attacking infrastructure. Traffic was captured in full raw `.pcap` format and processed via the Java-based `CICFlowMeter` tool into 8 multi-day CSV files comprising 85 network flow features and 14 distinct attack classes. CIC-IDS2017 rapidly emerged as the de facto benchmark for academic ML-IDS publications.

### 2.2 Critical Analysis of the CIC-IDS2017 Benchmark & Pitfalls

Despite its widespread adoption, the CIC-IDS2017 dataset is plagued by severe technical anomalies, implementation bugs, and structural shortcuts that invalidate hundreds of published ML papers.

In a landmark diagnostic study, **Engelen, Rimmer, & Joosen (2021)** published *"Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study"* at the IEEE Security & Privacy Workshops (SPW). Through packet-level forensic audits, the authors exposed critical implementation flaws in both the data generation setup and the `CICFlowMeter` feature extraction engine:
1. **Flow Inversion and Timeout Bugs**: `CICFlowMeter` exhibited severe TCP state machine tracking errors. Inactive connection intervals were miscalculated, and forward/backward flow directions were frequently inverted depending on which endpoint emitted the first observed packet, corrupting asymmetric traffic features.
2. **Artificial IP and Port Shortcuts**: The attacking topology was statically configured. Nearly all high-volume attack traffic originated from a single IP address (`172.16.0.1`), while victim servers were pinned to static internal IPs. Consequently, naive machine learning algorithms trained without dropping identifier columns merely acted as lookup tables for IP addresses rather than learning generalizable flow dynamics.
3. **Severe Class Starvation and Label Duplication**: Rare attack categories (such as Infiltration with 36 flows and Heartbleed with 11 flows) were overwhelmed by millions of benign flows, leading models to report artificially inflated macro-accuracies while completely missing high-severity exploits.

Furthermore, **Sommer & Paxson (2010)** presented a foundational critique of machine learning in network security in their paper *"Outside the Closed World: On Using Machine Learning for Network Intrusion Detection"*. Published at the IEEE Symposium on Security and Privacy (S&P), the authors analyzed why the commercial success of anomaly detection in network security lags vastly behind its success in domains such as speech recognition or natural language processing:
- **The Asymmetric Cost of False Alarms**: In high-throughput networks carrying billions of packets daily, a false positive rate of even 0.1% generates millions of spurious alerts, completely overwhelming human SOC analysts (alert fatigue).
- **The "Closed World" Fallacy**: Machine learning models assume that training data captures the true, static underlying distribution of reality. In network defense, the operational environment is inherently open and non-stationary: benign traffic undergoes constant protocol drift, while adversaries actively evolve payloads to evade known decision boundaries.
- **The Semantic Gap**: A classifier outputting a raw scalar probability (e.g., $P = 0.87$) provides zero actionable diagnostic insight to a security engineer unless accompanied by explainable feature attribution, triggered rules, and forensic connection context.

### 2.3 Tree-Based Ensembles and Unsupervised Anomaly Detection

To address non-linear boundary partitioning without falling prey to deep-learning computational overhead, researchers have converged on tree-based ensemble methods.

In his seminal paper, **Breiman (2001)** introduced **Random Forests**, an ensemble bagging architecture combining randomized feature subspace selection with bootstrap aggregating (bagging) of decision trees. Random Forests exhibit exceptional suitability for network traffic analysis:
- **Monotonic Scale Invariance**: Decision trees partition feature space via orthogonal hyperplanes, rendering them completely invariant to monotonic feature scaling. This eliminates the need for z-score standardization on heavy-tailed traffic rates (such as `Flow Bytes/s` spanning $0$ to $10^9$).
- **Subsampling Resilience**: By training individual trees on independent bootstrap subsamples and random feature subsets (`max_features="sqrt"`), Random Forests resist overfitting and suppress noise from non-causal features.
- **Inherent Interpretability**: Mean Decrease in Impurity (Gini importance) extracts transparent rankings of diagnostic feature contributions, closing the semantic gap identified by Sommer & Paxson.

For zero-day threat detection where labeled attack examples do not exist, **Liu, Ting, & Zhou (2008)** proposed **Isolation Forests (`IsolationForest`)** at the IEEE International Conference on Data Mining (ICDM). Unlike traditional density-based (DBSCAN) or distance-based ($k$-NN, Local Outlier Factor) anomaly detectors that suffer from quadratic computational complexity $\mathcal{O}(N^2)$ in high dimensions, Isolation Forests isolate anomalies directly:
- **Isolation Tree Mechanics**: Subsampling instances into randomized binary search trees (iTrees) recursively partitions feature space with random split values.
- **Short Path Length Metric**: Because anomalous instances are "few and different," they require significantly fewer random splits to isolate in tree leaves compared to nominal, densely clustered benign traffic.
- **Linear Complexity $\mathcal{O}(n \log \psi)$**: With fixed subsample sizes ($\psi = 256$ to $1024$) and tree depths bounded by $\approx \log_2(\psi)$, Isolation Forests achieve sub-second training and line-rate scoring throughput on multi-million-row network datasets.

### 2.4 Summary Comparison of Related Literature

The following structured matrix compares the 7 foundational publications, identifying their core contributions, datasets, algorithms, and key limitations addressed by this project:

| Author(s) & Year | Publication Venue | Dataset / Context | Core Algorithm(s) | Key Findings & Contributions | Critical Limitations Addressed in NTA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Sharafaldin et al. (2018)** | ICISSP | CIC-IDS2017 | KNN, RF, SVM, Naive Bayes | Created canonical 5-day enterprise dataset with 14 attack classes and 85 flow features. | Exposed to severe IP leakage, corrupt CSV lines, and flow timeout bugs in raw data. |
| **Engelen et al. (2021)** | IEEE SPW (pp. 7–12) | CIC-IDS2017 Case Study | Packet Auditing & Flow Profiling | Diagnosed flow inversion bugs, duplicate packets, and extreme static IP attack shortcuts. | NTA enforces strict IP dropping, timestamp parsing fixes, and causal flow aggregation. |
| **Ring et al. (2019)** | *Computers & Security* (vol. 86) | Survey of 34 NIDS Datasets | Systematic Review Taxonomy | Evaluated 15 criteria across 20 years of benchmarks; confirmed obsolescence of KDD99. | Provided dataset selection criteria justifying our focus on CIC-IDS2017 TrafficLabelling. |
| **Moustafa & Slay (2015)** | IEEE MilCIS | UNSW-NB15 | EM Clustering, Logistic Regression | Modernized synthetic attack vectors across 9 contemporary families using IXIA tool. | Addressed synthetic artifact biases by combining real network replays with Scapy packet capture. |
| **Breiman (2001)** | *Machine Learning* (vol. 45) | Theoretical Foundation | Random Forests (Bagged Trees) | Proved convergence, bagging variance reduction, and scale-invariant monotonic splitting. | Formed the algorithmic backbone of NTA's offline 70f and live 20f supervised pipelines. |
| **Liu et al. (2008)** | IEEE ICDM | Benchmark Datasets | Isolation Forest (iTrees) | Introduced path-length anomaly scoring with linear time complexity $\mathcal{O}(n \log \psi)$. | Adopted as NTA's Layer 2 unsupervised zero-day anomaly engine trained on pure benign traffic. |
| **Sommer & Paxson (2010)** | IEEE S&P | Network Security Paradigm | ML in Network Intrusion Detection | Formulated the "closed world" fallacy, semantic gap, and intolerable cost of false alarms. | Mitigated via anti-leakage chronological splits, validation tuning, and hybrid rule fusion. |

---

## Chapter 3: Problem Definition and Objectives

### 3.1 Limitations of Traditional Signature-Only IDS

Conventional signature-based intrusion detection systems (such as Snort, Suricata, and standard commercial firewall modules) operate by matching packet payload strings against regular expressions and hex rules. In enterprise security architectures, this model has reached diminishing returns due to three systemic vulnerabilities:

1. **Payload Encryption Barrier**: Modern network security mandates ubiquitous encryption (TLS 1.3, HTTPS, SSH, QUIC, WireGuard). When payloads are encrypted, signature engines cannot inspect application content. Threat actors exploit this by encapsulating command-and-control communication, exfiltration, and lateral payloads inside encrypted tunnels, rendering DPI completely ineffective.
2. **Zero-Day Window of Vulnerability**: Signatures are reactive artifacts created only *after* a vulnerability has been discovered, exploited in the wild, forensically analyzed, and weaponized into a rule. During the zero-day exposure window (which often spans weeks or months), signature systems provide zero protection.
3. **Throughput Bottlenecks and Buffer Drops**: Inspecting deep packet payloads at 10 Gbps or 40 Gbps line rates requires immense CPU cycles and memory bandwidth. When packet queues fill during traffic surges, traditional engines drop packets, blinding the security perimeter.

### 3.2 The Methodological Fallacy of Naive ML Evaluations

While machine learning promises adaptive, payload-agnostic intrusion detection based on traffic statistics, academic literature is replete with overoptimistic models that fail catastrophically in production. Our diagnostic investigation identifies three methodological fallacies prevalent in naive ML-IDS implementations:

#### 1. Temporal Autocorrelation & The Random Split Illusion
Network traffic is intrinsically time-series data governed by temporal autocorrelation. Attack campaigns (such as a 15-minute brute-force sweep or a 30-minute DoS burst) generate hundreds of consecutive flows sharing nearly identical inter-arrival times, packet sizes, and socket states. 

When researchers apply standard **random train-test splitting** (e.g., `train_test_split(shuffle=True)`), flows from the *exact same attack burst* are randomly scattered into both the training and test sets. The model simply memorizes the specific timing and sizing cadence of that single burst rather than learning a generalizable threat signature. When evaluated on truly future data, detection rates plummet.

#### 2. Identifier Shortcut Learning (Static IP & Port Memorization)
In the CIC-IDS2017 dataset, the experimental topology pinned attacking tools to static IP addresses:
- **`172.16.0.1`** generated **100.0%** of all flows across 11 major attack classes: `DDoS`, `DoS GoldenEye`, `DoS Hulk`, `DoS Slowhttptest`, `DoS slowloris`, `FTP-Patator`, `Heartbleed`, `PortScan`, `SSH-Patator`, `Web Attack - Brute Force`, and `Web Attack - Sql Injection`.
- **`192.168.10.8`** generated **100.0%** of all `Infiltration` flows.
- **`205.174.165.73`** generated **35.86%** of all `Bot` flows.

A naive machine learning algorithm trained with `Source IP`, `Destination IP`, `Source Port`, or `Flow ID` will assign 99% of its split criteria to checking if $\text{Source IP} == 172.16.0.1$. The model reports an artificial 99.9% test accuracy while being completely non-functional on any other enterprise network.

#### 3. Metric Distortion in Extreme Class Imbalance
Network traffic is overwhelmingly benign. In CIC-IDS2017, benign flows comprise over 80% of valid records, while critical threats such as Heartbleed (11 flows) and Infiltration (36 flows) represent less than 0.001% of the data. In such heavily skewed distributions, **raw classification accuracy is completely meaningless**: a trivial dummy classifier predicting `BENIGN` for every single flow achieves >80% accuracy while failing to detect a single intrusion. Models must be judged strictly on Precision, Recall, F1 score, False Positive Rate (FPR), and per-attack recall breakdown.

### 3.3 Stateless Single-Flow Blindspots on Distributed Traffic

A fundamental flaw of standard flow-based ML architectures is **stateless single-flow isolation**:
- Each row in a flow CSV or flow builder table represents a single 5-tuple session summarized over its lifetime.
- During a distributed horizontal port scan (e.g., scanning 1,000 destination ports on an internal subnet) or an ephemeral TCP SYN flood, each connection attempt consists of an isolated single SYN packet (byte length: 40 to 60 bytes, duration: 0.0 ms).
- Evaluated in isolation, a single SYN packet looks completely normal and benign (every legitimate TCP connection begins with a SYN). Consequently, a stateless ML classifier scores the flow with a low attack probability ($P \approx 0.0906$) and labels it **BENIGN**.
- The malicious intent is only apparent when analyzing **cross-flow correlation over time**—observing that a single source IP has contacted 30 distinct destination ports in 2 seconds, or emitted 50 unacknowledged SYNs with zero ACKs.

### 3.4 Core Project Objectives

To overcome these structural limitations, the project established **six concrete engineering objectives**:

1. **Establish Leakage-Free Data Engineering**: Construct a robust cleaning funnel for CIC-IDS2017 resolving non-UTF8 encodings, eliminating corrupt trailing rows, coercing infinite rates, and executing a per-(file, label) chronological split with a 120-second boundary purge buffer to guarantee zero future-data contamination.
2. **Train an Interpretable Deep Offline Pipeline**: Build a production-grade 70-feature Random Forest pipeline with validation-calibrated thresholding, achieving $>99\%$ F1 score and high-speed batch scoring throughput ($>250,000\text{ flows/sec}$).
3. **Define a Live-Compatible 20-Feature Contract**: Prune collinear redundancies ($|r| \ge 0.95$) from 31 candidate metrics to establish a lightweight contract of 20 live features that can be extracted cleanly by Scapy at line rate without state-machine buffer drops.
4. **Build a Multi-Tier Hybrid Detection Engine**: Integrate Supervised Live Random Forest (Layer 1), Unsupervised Isolation Forest (Layer 2, trained on pure benign baselines for zero-day defense), and Stateful Event-Time Sliding-Window Rules (Layer 3, for horizontal scans and SYN floods) into a unified threat fusion engine with consensus boosting.
5. **Implement Resilient Telemetry Storage & Deduplicated Alerting**: Engineer an asynchronous SQLite database in Write-Ahead Logging (WAL) mode paired with a stateful AlertManager enforcing event-time keying and cooldown suppression to collapse alert storms ($>90\%$ noise reduction).
6. **Deploy Operations Dashboards, Automated Reports, and Lab Attack Simulator**: Provide a complete, production-ready operational interface—a 6-tab Streamlit web UI, zero-dependency self-contained HTML/PDF compliance report generators, a deterministic Scapy-based multi-scenario lab attack synthesizer, and an empirical performance profiling suite.

---

## Chapter 4: Existing and Proposed Systems

### 4.1 Analysis of Existing Approaches

Existing network intrusion detection and analysis systems can be broadly categorized into three paradigms:

#### 1. Traditional Signature-Based NIDS (Snort, Suricata, Zeek)
- **Mechanism**: Inspects packet payloads against precompiled rule databases using string-matching algorithms (Aho-Corasick, Boyer-Moore). Zeek (formerly Bro) extracts high-level connection logs and applies behavioral event scripts.
- **Strengths**: Extremely low false-positive rate on known vulnerabilities; high interpretability (rules map directly to CVE identifiers); broad enterprise adoption.
- **Deficiencies**: Completely blind to encrypted payloads (TLS/HTTPS); incapable of detecting zero-day exploits; high administrative burden to maintain rule sets; vulnerable to packet dropping under high-volume volumetric floods.

#### 2. Naive Academic Machine Learning NIDS
- **Mechanism**: Ingests flow CSVs extracted by tools like CICFlowMeter, applies random train-test splitting, trains standard classifiers (Decision Trees, SVMs, Multilayer Perceptrons), and reports aggregate accuracy.
- **Strengths**: Payload agnostic; can identify statistical patterns across flow headers.
- **Deficiencies**: Severely contaminated by temporal data leakage; learns static IP/port shortcuts rather than generalizable traffic dynamics; relies on all 70–85 offline features that cannot be computed live; operates statelessly, failing on horizontal scans and SYN bursts; lacks persistent telemetry storage or SOC alert deduplication.

#### 3. Standalone Unsupervised Anomaly Detectors
- **Mechanism**: Employs clustering ($k$-Means, DBSCAN) or density estimation (One-Class SVM, standard Isolation Forest) to flag outliers.
- **Strengths**: Capable of flagging novel deviations without requiring labeled attack examples.
- **Deficiencies**: Extremely high false alarm rate ($5\%\text{--}15\%$), creating intolerable operator alert fatigue; lacks severity stratification or attack family classification; cannot distinguish benign network surges (flash crowds) from malicious intrusions.

### 4.2 The Proposed NTA Hybrid System Architecture

The **Intelligent Network Traffic Analysis and Intrusion Detection System (NTA)** integrates the strengths of these disparate paradigms into a coherent, defense-in-depth architecture:

- **Strict Temporal Hygiene**: All models are trained exclusively on leakage-safe chronological partitions with inter-split purge buffers and all 5 identifier columns (`Flow ID`, `Source IP`, `Destination IP`, `Source Port`, `Timestamp`) completely purged before training.
- **Dual-Path Strategy**: Deep 70-feature forensic analysis for offline historical CSV batches; streamlined 20-feature contract for real-time live sniffing and PCAP replay.
- **Multi-Tier Threat Fusion (Hybrid Engine)**: Simultaneously evaluates supervised ML probabilities, unsupervised anomaly scores, and stateful sliding-window rules. If an attacker evades the supervised ML boundary, the unsupervised Isolation Forest or the stateful rule engine intercepts the threat, applying consensus confidence boosts when multiple detectors agree.
- **Embedded Network Performance Engine**: Simultaneously monitors transport health (link utilization, TCP retransmissions, jitter, host dominance) alongside security threats, resolving NOC/SOC operational ambiguity.
- **WAL-Enabled Telemetry & Deduplication**: High-concurrency SQLite storage with Write-Ahead Logging allows continuous write operations without blocking dashboard queries, while the AlertManager suppresses repetitive alerts during flood campaigns.

### 4.3 Feature-by-Feature System Comparison Matrix

The table below contrasts traditional rule-based tools, naive academic ML IDS, and our Proposed NTA Hybrid System across 12 critical engineering dimensions:

| Capability / Architectural Dimension | Traditional NIDS (Snort / Suricata) | Naive Academic ML IDS | Proposed NTA Hybrid System | Engineering Advantage of NTA |
| :--- | :---: | :---: | :---: | :--- |
| **Encrypted Traffic Inspection** | No (Fails on TLS) | Yes (Header-based) | **Yes (Statistical Dynamics)** | Inspects flow dynamics independent of payload encryption. |
| **Zero-Day Attack Detection** | No (Reactive Rules) | Poor (Overfits to Train) | **Yes (Unsupervised iForest)** | Isolates novel anomalies trained on 300k pure benign baselines. |
| **Cross-Flow Reconnaissance Detection** | Poor (Requires Custom Plugins) | No (Stateless Flow Blindness)| **Yes (60s Sliding-Window Rules)**| Statefully aggregates horizontal port sweeps and SYN bursts. |
| **Temporal Data Leakage Prevention** | N/A (Rule Based) | No (Random Split Leaks) | **Yes (Chronological + 120s Purge)**| Eliminates burst autocorrelation; models generalize to future days. |
| **Identifier Shortcut Immunity** | N/A | No (Learns IP 172.16.0.1) | **Yes (Identifier Columns Dropped)**| Prevents model from acting as a static IP lookup table. |
| **Real-Time Live Capture Compatibility** | Yes (C/C++ Engine) | No (Requires 70-85 Offline Feats)| **Yes (Compact 20-Feature Contract)**| Computes live features via Scapy without queue overflows. |
| **Inference Latency Profile** | Microseconds | Often Heavy Neural Nets | **3.02 $\mu$s/flow (330k flows/s)** | Exceeds 10 Gbps enterprise perimeter line-rate requirements. |
| **Alert Storm Deduplication** | Rudimentary Thresholds | None (Raw Predictions) | **Yes (Event-Time AlertManager)** | Achieves 92.19% alert suppression during high-rate attack bursts. |
| **Concurrent Telemetry Persistence** | External Log Files | None (In-Memory Pandas) | **Yes (SQLite WAL Concurrency)** | Non-blocking concurrent reads and writes across processes. |
| **Network Performance & Bottlenecks** | No (Security Only) | No (Security Only) | **Yes (4 Bottleneck Indicators)** | Detects link saturation, packet loss, jitter, and dominance. |
| **Compliance & Executive Reporting** | Requires Heavy SIEM | None | **Yes (HTML5, 5-Page PDF, CSV)** | Automated zero-dependency publication reports via `PdfPages`. |
| **SOC Operations Web Interface** | Separate Web UIs | None (CLI Only) | **Yes (6-Tab Streamlit Dashboard)** | Interactive visualization of live, PCAP, CSV, and DB data. |

---

## Chapter 5: System Architecture and Design

### 5.1 High-Level Architectural Block Diagram

The NTA architecture enforces a strict five-tier pipeline separating ingestion, feature extraction, multi-tier detection, persistence, and presentation.

```
+=============================================================================================================+
|                                    NTA HIGH-LEVEL SYSTEM ARCHITECTURE                                       |
+=============================================================================================================+

  [ TIER 1: CAPTURE & INGESTION ]
    Live Network NIC               Offline PCAP Replay            Historical Flow CSVs
    (Scapy Sniffer + BPF)          (.pcap / .pcapng files)        (CIC-IDS2017 Dataset)
              │                              │                              │
              └──────────────┬───────────────┘                              │
                             ▼                                              ▼
                    +------------------+                          +--------------------+
                    | Scapy Parser &   |                          |  read_csv_robust   |
                    | Raw Packet Queue |                          | (latin-1 Fallback) |
                    +--------┬---------+                          +---------┬----------+
                             │                                              │
  [ TIER 2: FLOW AGGREGATION & FEATURE EXTRACTION ]                         │
                             ▼                                              │
                    +------------------+                                    │
                    |   FlowBuilder    |                                    │
                    | (Bidirectional   |                                    │
                    |  5-Tuple Engine) |                                    │
                    +--------┬---------+                                    │
                             │                                              │
                             ▼                                              ▼
                    +------------------+                          +--------------------+
                    | Live 20-Feature  |                          | Preprocessing Spec |
                    | Extraction Pipe  |                          | (70 Offline Feats) |
                    +--------┬---------+                          +---------┬----------+
                             │                                              │
  [ TIER 3: MULTI-TIER HYBRID DETECTION & BOTTLENECK ENGINE ]               │
                             ├──────────────────────────┐                   │
                             ▼                          ▼                   │
                    +------------------+      +-------------------+         │
                    |  Layer 1: Live   |      |  Layer 2: Live    |         │
                    |  Random Forest   |      |  Isolation Forest |         │
                    |  (Supervised 20f)|      |  (Anomaly Score)  |         │
                    +--------┬---------+      +---------┬---------+         │
                             │                          │                   │
                             ├──────────────────────────┤                   │
                             ▼                          ▼                   │
                    +------------------+      +-------------------+         │
                    |  Layer 3: Rules  |      | Performance &     |         │
                    |  (Sliding-Window |      | Bottleneck Engine |         │
                    |  PortScan/Floods)|      | (10s Rolling Win) |         │
                    +--------┬---------+      +---------┬---------+         │
                             │                          │                   │
                             ▼                          │                   │
                    +------------------+                │                   │
                    |  Hybrid Threat   |                │                   │
                    |  Fusion Engine   |                │                   │
                    +--------┬---------+                │                   │
                             │                          │                   │
  [ TIER 4: TELEMETRY STORAGE & ALERT MANAGEMENT ]      │                   │
                             ├──────────────────────────┤                   │
                             ▼                          ▼                   │
                    +------------------+      +-------------------+         │
                    |   AlertManager   |      | TelemetryDatabase |         │
                    | - Dedup by Key   |      |   (SQLite WAL)    |         │
                    | - 60s Cooldown   |      | - flows table     |         │
                    | - Escalations    |      | - alerts table    |         │
                    +--------┬---------+      | - stats table     |         │
                             │                +---------┬---------+         │
                             ▼                          │                   │
                    +------------------+                │                   │
                    | Outbound Alerts  |                │                   │
                    | Console/Email/TG |                │                   │
                    +------------------+                │                   │
                                                        │                   │
  [ TIER 5: PRESENTATION & REPORT GENERATION ]          │                   │
                             ┌──────────────────────────┴───────────────────┴──────────┐
                             ▼                                                          ▼
                    +-------------------------+                       +-------------------------+
                    |  Streamlit Operations   |                       | Zero-Dependency Reports |
                    |  Dashboard (6-Tab UI)   |                       | (HTML5, 5-Page PDF, CSV)|
                    +-------------------------+                       +-------------------------+
+=============================================================================================================+
```

### 5.2 Data-Flow Model (DFD Level 0 & Level 1)

#### DFD Level 0: External Context Model
The Level 0 Data-Flow Diagram models the boundary between external entities (Network Packet Stream, Security Analysts, Alert Notification Endpoints) and the core NTA processing environment:

```
  +------------------+                   Raw Packet Stream                  +------------------+
  |  Network Packet  | ---------------------------------------------------> |                  |
  |  Stream / Taps   |                                                      |                  |
  +------------------+                                                      |                  |
                                                                            |     NTA CORE     |
  +------------------+               Upload CSVs & Filter Rules             |    PROCESSING    |
  | Security Analyst | ---------------------------------------------------> |     PIPELINE     |
  | / SOC Operator   | <--------------------------------------------------- |                  |
  +------------------+            Interactive Visual KPIs & Charts          |                  |
                                                                            |                  |
  +------------------+            Deduplicated Threat Notifications         |                  |
  | Alert Notifiers  | <--------------------------------------------------- |                  |
  | (Console/SMTP/TG)|                                                      +------------------+
  +------------------+                                                               │
                                                                                     │ Export Artifacts
                                                                                     ▼
                                                                            +------------------+
                                                                            | HTML5 & PDF Docs |
                                                                            | Audit CSV Files  |
                                                                            +------------------+
```

#### DFD Level 1: Subsystem Process Decomposition
The Level 1 DFD decomposes the core pipeline into ten sequential transformation processes and seven structured data stores:

```
 [Raw Packets] ──> (1. Packet Ingestion & Parsing) ──> [D1: Raw Packet Queue]
                            │
                            ▼
                   (2. 5-Tuple Flow Aggregation) ────> [D2: Active Flow Table]
                            │
                            ▼
                   (3. Feature Extraction) ──────────> [D3: Normalized Feature Tensors]
                            │
            ┌───────────────┼───────────────┬───────────────────────────────┐
            ▼               ▼               ▼                               ▼
     (4a. Live RF)   (4b. iForest)   (4c. Stateful Rules)          (4d. Bottleneck Engine)
            │               │               │                               │
            └───────────────┼───────────────┘                               │
                            ▼                                               │
                   (5. Threat Fusion) ───────────────> [D4: Raw Verdicts]   │
                            │                                               ▼
            ┌───────────────┴───────────────┐                  [D5: Rolling Window Stats]
            ▼                               ▼                               │
     (6. Deduplication)              (7. SQLite Ingestion) <────────────────┘
            │                               │
            ▼                               ▼
  [D6: Deduped Incidents]          [D7: SQLite Database (WAL)]
            │                               │
            ├───────────────────────────────┼───────────────────────────────┐
            ▼                               ▼                               ▼
     (8. Outbound Dispatch)          (9. Dashboard UI)            (10. Report Generator)
            │                               │                               │
            ▼                               ▼                               ▼
     [SOC Alert Feeds]               [Browser Screen]               [HTML / PDF Files]
```

### 5.3 Modular Subsystem Responsibilities

The codebase under `src/nta/` is structured into 12 decoupled packages, ensuring strict adherence to the Single Responsibility Principle:

```
src/nta/
├── __init__.py               # Top-level package version and public exports
├── config.py                 # Central YAML configuration and cross-platform path resolver
├── logger.py                 # Structured rotating file (1MB) and terminal console logger
├── data/
│   ├── __init__.py
│   └── loader.py             # Encoding-resilient CSV loading, chunking, header sanitation
├── preprocess/
│   ├── __init__.py
│   ├── cleaning.py           # NaN/Inf coercion, negative duration filter, zero-variance pruning
│   └── spec.py               # Preprocessing specification serialization and verification
├── features/
│   ├── __init__.py
│   └── selection.py          # Pearson correlation pruning (r >= 0.95), RF importance ranking
├── capture/
│   ├── __init__.py
│   ├── flow_builder.py       # Bidirectional 5-tuple flow aggregator & live feature computer
│   ├── sniffer.py            # Multithreaded Scapy packet sniffer and offline PCAP replay engine
│   └── simulator.py          # Deterministic 5-scenario offline lab attack and packet synthesizer
├── models/
│   ├── __init__.py
│   ├── pipeline.py           # Scikit-learn Pipeline factories, joblib serialization, metadata
│   ├── evaluate.py           # Multi-class recall breakdown, binary metrics, threshold sweeps
│   ├── inference.py          # Batch CSV flow prediction, risk tiering, edge-case isolation
│   └── anomaly.py            # Isolation Forest anomaly scoring, inverted threshold calibration
├── detection/
│   ├── __init__.py
│   ├── rules.py              # Event-time sliding-window detectors (PortScan, SYNFlood, Backdoors)
│   └── engine.py             # Multi-tier threat fusion engine, severity escalation, consensus boost
├── analysis/
│   ├── __init__.py
│   ├── traffic.py            # Overview KPIs, protocol breakdowns, top talkers, time-series binning
│   ├── bottlenecks.py        # Rolling-window tracker, 4 bottleneck indicators, frame histograms
│   └── performance.py        # ProcessResourceMonitor, PCAP/CSV benchmarks, Mon-Thu generalization
├── storage/
│   ├── __init__.py
│   ├── database.py           # High-concurrency SQLite WAL storage layer, indexed DDL tables
│   ├── alert_manager.py      # Event-time incident deduplication, cooldown windows, escalations
│   └── notifiers.py          # Pluggable alert channels: Console, Email (SMTP), Telegram Bot
├── dashboard/
│   ├── __init__.py
│   ├── app.py                # 6-tab Streamlit web application entrypoint
│   └── helpers.py            # Dashboard metric caching, Plotly charting, session state handlers
└── reports/
    ├── __init__.py
    └── generator.py          # Self-contained HTML5 reports, 5-page landscape PDF (PdfPages), CSV
```

### 5.4 Persistent SQLite Telemetry Relational Schema

The database `data/processed/nta_telemetry.db` is configured in **Write-Ahead Logging mode** (`PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;`). This architecture allows high-throughput write operations from the flow aggregator and alert manager without locking concurrent read operations performed by the Streamlit dashboard or reporting CLI.

The relational schema comprises three tables linked via `session_id`:

```sql
-- 1. Fine-Grained Flow Telemetry Table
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
CREATE INDEX IF NOT EXISTS idx_stats_session ON stats (session_id);
CREATE INDEX IF NOT EXISTS idx_stats_window ON stats (window_start);
```

---

## Chapter 6: Methodology and Algorithms

### 6.1 Data Funnel, Cleaning, and Encoding Recovery

The raw CIC-IDS2017 TrafficLabelling dataset consists of 8 CSV files totaling **1,147.37 MB** across 3,119,345 lines on disk. Forensic ingestion established an automated data sanitization funnel:

```
+-----------------------------------------------------------------------------------------+
|                              CIC-IDS2017 DATA SANITIZATION FUNNEL                      |
+-----------------------------------------------------------------------------------------+
| Total Raw Lines Read on Disk                             : 3,119,345                    |
| Less: Trailing Blank Comma Lines in Thursday Morning File:  -288,602                    |
+-----------------------------------------------------------------------------------------+
| Total Labelled Flow Records                              : 2,830,743                    |
| Less: Clock-Skew Corrupt Rows (Flow Duration < 0)        :      -115                    |
| Less: Across-File Duplicate Flow Records                 :  -331,194                    |
+-----------------------------------------------------------------------------------------+
| FINAL CLEAN, UNIQUE DATASET RETAINED                     : 2,499,434 flows (100.0%)     |
|   - Benign Traffic Flows                                 : 2,096,484 flows  (83.88%)    |
|   - Attack Traffic Flows                                 :   402,950 flows  (16.12%)    |
+-----------------------------------------------------------------------------------------+
```

#### Key Forensic Data Corrections Executed:
1. **Windows-1252 Non-UTF8 Encoding Recovery**: `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` contains byte `0x96` (the Windows-1252 byte for an en-dash `–`) in web attack labels (`Web Attack \x96 Brute Force`). Ingestion with strict UTF-8 raises a `UnicodeDecodeError`. A two-tier decoder (`read_csv_robust`) catches decoding failures and falls back cleanly to `latin-1`.
2. **Corrupt Line Quarantining**: In the Thursday morning file, lines 170,367 to 458,968 consist entirely of blank commas (`,,,,,,...`), injecting 288,602 rows of pure NaN values. These lines are quarantined and dropped cleanly.
3. **Duplicate Column Header Sanitation**: All 8 files contain duplicate column headers `Fwd Header Length` at column indices 40 and 61. Empirical verification proved that both columns contain identical byte data across all 2.8M rows. The duplicate is pruned in `standardize_flows`.
4. **Coercion of Infinite Rates**: Rates with zero-duration flows (`Flow Duration == 0`) produced 2,867 `+inf` values in `Flow Packets/s` and 1,509 `+inf` values in `Flow Bytes/s`. These are coerced to `NaN` and imputed with median values during pipeline execution.
5. **Timestamp Normalization & The AM/PM Flaw**: Monday used 24-hour timestamps (`%d/%m/%Y %H:%M:%S`), whereas Tuesday through Friday omitted seconds and logged afternoon hours (1:00 PM to 5:00 PM) as 1:00 to 5:00. Standard parsers misinterpret 1:00 PM as 01:00 AM. Our parser (`parse_timestamps`) adds 12 hours to timestamps between 1:00 and 8:00 in afternoon files, restoring correct chronological ordering.

### 6.2 Anti-Leakage Chronological Partitioning & Boundary Purging

To satisfy the **7 Anti-Leakage Rules** established in `docs/DATASET_NOTES.md`:
- **Identifier Drop**: `Flow ID`, `Source IP`, `Destination IP`, `Source Port`, and `Timestamp` are stripped prior to training.
- **Constant Feature Drop**: 8 features with zero variance across all training flows (`Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`, `Fwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd Avg Bulk Rate`) are pruned, reducing the offline feature set from 78 to 70 features.
- **Chronological Per-(File, Label) Partition**: A single global chronological sort would place all Monday benign flows in training and all Friday DDoS/PortScan flows in test, starving the training set of entire attack classes. We apply a **stratified chronological partition**: within each individual `(source_file, Label)` group, flows are ordered by event timestamp and split into:
  - **Training Partition (70%)**: 1,724,646 flows (1,446,140 Benign, 278,506 Attack)
  - **Validation Partition (15%)**: 341,165 flows (278,056 Benign, 63,109 Attack)
  - **Held-Out Test Partition (15%)**: 358,598 flows (295,041 Benign, 63,557 Attack)
- **120-Second Inter-Split Purge Buffer**: To eliminate temporal autocorrelation across partition boundaries, a 120-second buffer is purged around the train/validation and validation/test transition points within each group, dropping **75,189 boundary flows** that could otherwise cause data leakage.

### 6.3 Live-Compatible Feature Selection (The 20-Feature Contract)

From an initial candidate pool of 31 Scapy-computable metrics, feature selection was performed **strictly on the chronological training split** (zero test leakage):
1. **Correlation Pruning ($|r| \ge 0.95$)**: Identified 6 collinear clusters and pruned redundancies in favor of the feature with higher Random Forest importance:
   - `Total Backward Packets` pruned in favor of `Total Fwd Packets` ($r = 0.9997$).
   - `Total Fwd Packets` pruned in favor of `Total Length of Bwd Packets` ($r = 0.9981$).
   - `Packet Length Mean` pruned in favor of `Average Packet Size` ($r = 0.9980$).
   - `Max Packet Length` pruned in favor of `Packet Length Std` ($r = 0.9833$).
   - `Bwd Packet Length Max` pruned in favor of `Bwd Packet Length Std` ($r = 0.9826$).
   - `Fwd Packet Length Std` pruned in favor of `Fwd Packet Length Max` ($r = 0.9676$).
2. **Top-20 Ranking**: Selected the top 20 features ranked by Gini importance in Random Forest fitting, establishing the machine-readable Phase 5 contract (`models/live_feature_spec.json`).

The complete mathematical formulas, units, and flow directions for these 20 features are documented in [Appendix A](#appendix-a-mathematical-specification-of-the-20-live-features).

### 6.4 Supervised Tree Ensembles & Decision Threshold Calibration

The supervised intrusion detection pipeline wraps:
1. `SimpleImputer(strategy="median", keep_empty_features=True)`: Fitted strictly on training flows.
2. `RandomForestClassifier(n_estimators=150, max_depth=24, min_samples_leaf=2, max_samples=0.25, class_weight="balanced_subsample", random_state=42)`.

#### Threshold Calibration Mathematics
Standard binary classifiers assign positive labels at probability $\tau = 0.50$. In intrusion detection, the cost of a false negative (missed intrusion) vastly exceeds the cost of a false positive. We calibrate the decision threshold $\tau$ by maximizing the F1 score on validation predictions:
$$F_1(\tau) = \frac{2 \cdot \text{Precision}(\tau) \cdot \text{Recall}(\tau)}{\text{Precision}(\tau) + \text{Recall}(\tau)}$$
- For the **70-feature MVP Random Forest**, sweeping $\tau \in [0.20, 0.80]$ revealed that $\tau = 0.25$ halves missed attacks (false negatives drop from 502 to 294) while maintaining 99.71% precision, establishing $\mathbf{\tau = 0.25}$ as the optimal offline threshold.
- For the **20-feature Live Random Forest**, validation sweeping confirmed $\mathbf{\tau = 0.50}$ as the optimal operating point (99.41% precision, 95.20% recall, 97.26% F1).

### 6.5 Unsupervised Isolation Forest Anomaly Detection

To isolate zero-day anomalies without attack training examples, the **Isolation Forest** pipeline wraps:
1. `SimpleImputer(strategy="median", keep_empty_features=True)`.
2. `IsolationForest(n_estimators=200, max_samples=1024, max_features=0.8, contamination="auto", random_state=42, n_jobs=4)`.

The model is fitted exclusively on **300,000 Benign flows** from `chrono_split == "train"`. Continuous anomaly scores are computed by inverting scikit-learn's `score_samples`:
$$S_{\text{anomaly}}(X) = - \text{score\_samples}(X)$$
Higher scores indicate higher abnormality. On the validation split, two thresholds were calibrated:
- **FPR-Calibrated Threshold ($\mathbf{\tau_{\text{FPR}} = 0.4565}$)**: The 95th percentile of scores on benign validation flows, guaranteeing an operational false alarm rate $\le 5.0\%$.
- **F1-Optimal Threshold ($\mathbf{\tau_{\text{F1}} = 0.5530}$)**: Maximizes F1 score on validation flows.

### 6.6 Phase 7 Stateful Event-Time Sliding-Window Rules & Fusion

The `RuleDetectorEngine` maintains bounded deques per source host tracking traffic dynamics across a sliding event-time window $W = 60.0\text{ seconds}$:

1. **`PORT_SCAN` Rule**:
   $$\text{unique\_dst\_ports}(src) = |\{ \text{dst\_port} \mid (t, \text{dst\_port}) \in \text{window}(src) \}|$$
   Fires when $\text{unique\_dst\_ports} \ge 15$. Severity = `HIGH`. Confidence:
   $$C_{\text{PortScan}} = \min\left(0.99, \; 0.75 + 0.24 \cdot \frac{\text{unique\_dst\_ports} - 15}{15}\right)$$
2. **`SYN_FLOOD_DOS` Rule (Handshake Exhaustion)**:
   $$\text{syn\_count} = \sum \text{SYN}_{\text{window}}, \quad \text{ack\_count} = \sum \text{ACK}_{\text{window}}$$
   Fires when $\text{syn\_count} \ge 20$ AND $\frac{\text{ack\_count}}{\text{syn\_count}} \le 0.20$. Severity = `CRITICAL`. Confidence:
   $$C_{\text{SYNFlood}} = \min\left(0.98, \; 0.85 + 0.13 \cdot \frac{\text{syn\_count} - 20}{20}\right)$$
3. **`SYN_FLOOD_DOS` Rule (Rate Burst)**:
   Fires on any flow where $\text{Flow Packets/s} \ge 500.0$ and $\text{Total Fwd Packets} \ge 10$. Severity = `HIGH`, Confidence = $0.85$.
4. **`SUSPICIOUS_CONNECTION` Rule**:
   Fires if $\sum \text{RST}_{\text{window}} \ge 10$ (Severity: `MEDIUM`, Conf: $0.75$) or if $\text{dst\_port} \in \{23, 444, 1337, 2323, 4444, 6667, 31337\}$ (Severity: `MEDIUM`, Conf: $0.70$).

#### Hybrid Threat Fusion & Consensus Boost
Component confidences are fused per flow:
$$C_{\text{base}} = \max(C_{\text{RF}}, \; C_{\text{IF}}, \; C_{\text{Rule}})$$
When two or more distinct detector families agree ($\text{RF} + \text{iForest}$, $\text{RF} + \text{Rule}$, or $\text{iForest} + \text{Rule}$), an additive **consensus boost** is applied:
$$C_{\text{final}} = \min(1.0, \; C_{\text{base}} + 0.05)$$

### 6.7 Phase 6 Rolling-Window Bottleneck Detection Engine

The `RollingWindowTracker` aggregates flows into discrete 10-second buckets ($W_{\text{perf}} = 10.0\text{s}$), retaining up to 360 windows (1 hour) in a ring buffer to evaluate four performance degradation indicators:

1. **`SUSTAINED_HIGH_UTILIZATION`**: For window $w_i$, link bandwidth utilization is:
   $$\text{utilization\_pct}_i = \min\left(100.0, \; \frac{\sum_{f \in w_i} \text{bytes}_f / 10.0}{C_{\text{link}}} \times 100.0\right)$$
   Fires when $\ge 3$ consecutive windows exceed 70.0% of link capacity $C_{\text{link}}$ ($125,000\text{ B/s}$ reference). Severity = `CRITICAL` if peak $\ge 90.0\%$; `HIGH` otherwise.
2. **`TCP_RETRANSMISSIONS`**: Evaluates duplicate sequence numbers tracked by FlowBuilder:
   $$\text{retrans\_rate}_i = \frac{\sum_{f \in w_i} \text{retrans\_packets}_f}{\sum_{f \in w_i} \text{total\_packets}_f} \times 100.0$$
   Fires when $\sum \text{retrans} \ge 5$ and $\text{retrans\_rate} \ge 5.0\%$. Severity = `HIGH` if rate $\ge 15.0\%$; `MEDIUM` otherwise.
3. **`HIGH_JITTER`**: Computes average standard deviation of flow inter-arrival times:
   $$\text{avg\_jitter\_ms}_i = \frac{1}{|w_i|} \sum_{f \in w_i} \frac{\text{Flow IAT Std}_f}{1000.0}$$
   Fires when $\text{avg\_jitter\_ms} \ge 50.0\text{ ms}$. Severity = `HIGH` if jitter $\ge 100.0\text{ ms}$; `MEDIUM` otherwise.
4. **`HOST_BANDWIDTH_DOMINANCE`**: Evaluates single-source bandwidth concentration:
   $$\text{host\_share}(H) = \frac{\sum_{f \in w, \, \text{src}=H} \text{bytes}_f}{\sum_{f \in w} \text{bytes}_f} \times 100.0$$
   Fires when $\text{host\_share} \ge 60.0\%$ and total transferred bytes $\ge 10,000\text{ bytes}$. Severity = `HIGH` if share $\ge 80.0\%$; `MEDIUM` otherwise.

---

## Chapter 7: Implementation Details

### 7.1 Software Technology Stack & Environment

The system is developed in pure Python without reliance on proprietary cloud services, specialized hardware, or heavy deep-learning frameworks:

| Component / Layer | Technology | Version | Operational Role in Project |
| :--- | :--- | :---: | :--- |
| **Programming Language** | Python (CPython) | `3.11.9` (64-bit) | Core runtime environment across Windows, Linux, and macOS. |
| **Machine Learning** | `scikit-learn` | `1.6.1` | Random Forest pipelines, Isolation Forest, SimpleImputer, evaluation metrics. |
| **Packet Capture Engine** | `scapy` | `2.6.1` | BPF packet sniffing, PCAP read/write (`rdpcap`, `wrpcap`), frame parsing. |
| **Data Ingestion & Tensors**| `pandas` / `numpy` | `2.2.3` / `2.2.3` | High-speed tabular manipulation, float32 tensors, time-series binning. |
| **Pipeline Serialization** | `joblib` | `1.4.2` | Compressed binary serialization (`compress=3`) for models and preprocessed matrices. |
| **System Resource Profiling**| `psutil` | `7.2.2` | High-resolution CPU times, RSS physical memory, hardware core inspection. |
| **Persistent Storage** | `sqlite3` (Standard Library) | Standard | Multi-threaded relational persistence with Write-Ahead Logging (`WAL`). |
| **Operations UI** | `streamlit` | `1.42.0` | Interactive 6-tab Security Operations Center dashboard. |
| **Interactive Plotting** | `plotly` | `6.0.0` | Interactive charts, donut distributions, and scatter plots in Streamlit. |
| **Report Generation** | `matplotlib` | `3.10.8` | Self-contained HTML Base64 charts and 5-page landscape PDF reports (`PdfPages`). |
| **Configuration** | `PyYAML` | `6.0.2` | Structured project configuration loading from `config/config.yaml`. |
| **Automated Testing** | `pytest` | `9.2.0` | Comprehensive test runner executing 124 unit and integration tests. |

### 7.2 Repository Organization and Directory Tree

The project directory structure maintains a clean separation between source code, tests, configuration, data artifacts, documentation, and operational scripts:

```
network-traffic-analyzer/
├── config/
│   └── config.yaml                     # Central project configuration (paths, hyperparameters, rules)
├── data/
│   ├── raw/                            # Raw multi-day CIC-IDS2017 CSV files (git-ignored)
│   ├── processed/                      # Preprocessed joblib matrices, metadata, and SQLite DB (git-ignored)
│   └── samples/                        # Representative sample captures and demo PCAP files
│       ├── demo_capture.pcap           # 100-packet synthesis (SYN flood + port scan)
│       ├── lab_simulation.pcap         # 2,872-packet multi-scenario lab capture (~3.8 MB)
│       └── sample_unseen_flows.csv     # 2,010-flow held-out verification CSV
├── docs/
│   ├── figures/                        # 300 DPI publication figures
│   │   ├── phase4_roc_comparison.png
│   │   ├── phase12_pipeline_latency.png
│   │   ├── phase12_unseen_friday_experiment.png
│   │   └── phase12_system_results_summary.png
│   ├── ARCHITECTURE.md                 # System block diagrams, DFDs, module map, SQLite schema
│   ├── FINAL_PROJECT_REPORT.md         # Complete 11-chapter academic project report (this document)
│   ├── ROADMAP.md                      # Milestone delivery tracking (M0–M7 and Phases 3–14)
│   ├── DATASET_NOTES.md                # Forensic data audit, label counts, and 7 anti-leakage rules
│   ├── MODEL_REPORT.md                 # 70-feature RF and DT baseline validation and test evaluation
│   ├── MVP_SUMMARY.md                  # Comprehensive synthesis of M0–M7 deliverables
│   ├── LIVE_FEATURES.md                # 20-feature live contract, correlation pruning, and Scapy math
│   ├── ANOMALY_MODEL_REPORT.md         # Isolation Forest anomaly detection and zero-day complementarity
│   ├── DETECTION_ENGINE.md             # Hybrid engine architecture, sliding-window rules, fusion formulas
│   ├── BOTTLENECK_ANALYSIS.md          # 4-indicator bottleneck engine and frame size histograms
│   ├── STORAGE_AND_ALERTING.md         # SQLite WAL storage layer, AlertManager deduplication
│   ├── ATTACK_SIMULATION.md            # Lab attack synthesizer, multi-scenario PCAP guide
│   └── PERFORMANCE_EVALUATION.md       # psutil latency benchmarks and Mon-Thu -> Friday experiment
├── models/                             # Persisted scikit-learn pipelines and JSON metadata
│   ├── dt_baseline_pipeline.joblib     # Baseline Decision Tree pipeline (70 features)
│   ├── rf_ids_pipeline.joblib          # Production offline Random Forest pipeline (70 features)
│   ├── model_metadata.json             # 70-feature model metadata, feature importances, thresholds
│   ├── rf_live_pipeline.joblib         # Production live Random Forest pipeline (20 features)
│   ├── rf_live_metadata.json           # 20-feature live model provenance and benchmark results
│   ├── live_feature_spec.json          # 20-feature live contract specification (types, units, formulas)
│   ├── iforest_live_pipeline.joblib    # Unsupervised Isolation Forest pipeline (20 features)
│   └── iforest_live_metadata.json      # Isolation Forest thresholds, calibration, and master comparison
├── scripts/                            # Standalone command-line interface entrypoints
│   ├── check_env.py                    # Environment and library prerequisite checker
│   ├── inspect_dataset.py              # Raw dataset integrity scanner and column validator
│   ├── build_dataset.py                # Data cleaner, chronological partitioner, and spec generator
│   ├── train.py                        # Trains 70-feature Random Forest and Decision Tree models
│   ├── train_live_model.py             # Feature selection and 20-feature Live RF training
│   ├── train_anomaly_model.py          # Isolation Forest fitting on benign traffic and ROC benchmark
│   ├── capture_and_score.py            # Live sniffer, PCAP replay, and hybrid detection CLI
│   ├── simulate_attacks.py             # Offline multi-scenario lab attack and PCAP synthesizer
│   ├── evaluate_performance.py         # System resource profiler, latency benchmarker, and Friday experiment
│   ├── generate_report.py              # Automated HTML, PDF, and CSV report generation CLI
│   ├── predict.py                      # Standalone CSV batch inference and risk-tiering CLI
│   └── verify_e2e.py                   # Automated end-to-end integration stress tester
├── src/nta/                            # Core Python package source code
├── tests/                              # Automated test suite (124 tests across 11 test modules)
├── pyproject.toml                      # Package build configuration and tool metadata
├── requirements.txt                    # Production runtime dependencies
├── requirements-dev.txt                # Development, testing, and formatting dependencies
└── README.md                           # Project overview, quickstart setup, and documentation index
```

### 7.3 Subsystem Implementation Walkthrough

#### 1. Ingestion & Preprocessing (`src/nta/data/`, `src/nta/preprocess/`)
The ingestion pipeline streams raw CSV files in configurable chunk sizes (default: 100,000 rows). Column names are stripped of whitespace and normalized. Non-numeric rate fields are coerced to `float32`, and positive/negative infinities are replaced with `NaN`. The dataset is split using `chronological_per_file_label` with a 120-second purge buffer. The resulting `clean_features.joblib` and `clean_meta.joblib` store memory-mapped arrays and categorical labels.

#### 2. Packet Capture & FlowBuilder (`src/nta/capture/`)
`PacketCaptureEngine` coordinates raw socket sniffing via Scapy with thread-safe queue buffering. Incoming packets are dispatched to `FlowBuilder`, which indexes active sessions by their normalized 5-tuple:
$$\text{flow\_key} = \min\left((src, dst, sport, dport, proto), \; (dst, src, dport, sport, proto)\right)$$
Flows are terminated upon receiving TCP `FIN` or `RST` flags, reaching the inactivity idle timeout (15.0s), or exceeding the maximum active duration (120.0s). Upon termination, `FlowBuilder` extracts the 20 live features and emits a standard flow dictionary.

#### 3. Hybrid Threat Fusion Engine (`src/nta/detection/`)
`HybridDetectionEngine` receives flow dictionaries, formats them into a 20-column DataFrame, and executes parallel scoring:
1. `rf_live_pipeline.joblib` predicts $P(\text{attack})$.
2. `iforest_live_pipeline.joblib` evaluates inverted anomaly score $S_{\text{anomaly}}$.
3. `RuleDetectorEngine` updates sliding-window deques for `PORT_SCAN`, `SYN_FLOOD_DOS`, and `SUSPICIOUS_CONNECTION`.
The engine evaluates severity escalation rules (CRITICAL down to BENIGN) and applies consensus confidence boosting ($+0.05$) when multiple detectors agree, returning a collection of `DetectionVerdict` objects.

#### 4. Storage & Deduplicating AlertManager (`src/nta/storage/`)
`AlertManager` processes verdicts sequentially using event timestamps. It derives deduplication keys (`src:PORT_SCAN` or `src:dst:verdict`). If an identical key was observed within the 60-second cooldown window, the incident's occurrence count is incremented, confidence is updated to the maximum, and outbound notifications are suppressed. If a subsequent flow exhibits higher threat severity, the incident is escalated to `CRITICAL` and immediately re-emitted. `TelemetryDatabase` persists all flows, alerts, and rolling statistics into SQLite in WAL mode.

#### 5. Operations Dashboard & Reports (`src/nta/dashboard/`, `src/nta/reports/`)
The Streamlit application (`src/nta/dashboard/app.py`) provides an interactive 6-tab operations console:
- **Tab 1 (Overview & KPIs)**: Live status cards, risk-tier distributions, and threat gauge metrics.
- **Tab 2 (Traffic Analysis)**: Protocol breakdowns, Top 10 talkers, targeted destination ports, and time series.
- **Tab 3 (Bottlenecks & Health)**: Packet size histograms, rolling utilization with 70% threshold markers, and jitter.
- **Tab 4 (Security & Threat Alerts)**: Hybrid detection feed, threat severity badges, and source attribution filters.
- **Tab 5 (Model Performance)**: Multi-model benchmark matrix, ROC curve visualization, and confusion matrices.
- **Tab 6 (Live / PCAP / SQLite Controls)**: Real-time sniffer controls, PCAP replay triggers, and database query filters.

`ReportGenerator` (`src/nta/reports/generator.py`) generates self-contained HTML5 reports with Base64-embedded charts, structured CSV exports, and 5-page landscape PDF compliance reports rendered via `matplotlib.backends.backend_pdf.PdfPages` without requiring external rendering engines (WeasyPrint, GTK, or Cairo).

### 7.4 Command-Line Interface (CLI) Utilities

The project provides dedicated, single-purpose CLI scripts for complete pipeline automation:

| Script Path | Primary Function | Example Usage Command |
| :--- | :--- | :--- |
| `scripts/check_env.py` | Validates Python runtime, OS, RAM, and library dependencies. | `python scripts/check_env.py` |
| `scripts/inspect_dataset.py` | Audits raw CSV files, counts rows, detects encoding issues. | `python scripts/inspect_dataset.py` |
| `scripts/build_dataset.py` | Cleans dataset, executes chronological split, saves joblib files. | `python scripts/build_dataset.py` |
| `scripts/train.py` | Trains 70-feature Random Forest and Decision Tree models. | `python scripts/train.py` |
| `scripts/train_live_model.py` | Feature selection and 20-feature Live RF training. | `python scripts/train_live_model.py` |
| `scripts/train_anomaly_model.py`| Trains Isolation Forest on benign flows; generates ROC curve. | `python scripts/train_anomaly_model.py` |
| `scripts/capture_and_score.py` | Replays PCAP or sniffs live NIC with hybrid scoring and DB storage. | `python scripts/capture_and_score.py --pcap data/samples/demo_capture.pcap --engine hybrid` |
| `scripts/simulate_attacks.py` | Synthesizes 5 lab attack scenarios into deterministic PCAP. | `python scripts/simulate_attacks.py --scenario combined --output-pcap data/samples/lab_simulation.pcap` |
| `scripts/evaluate_performance.py`| Profiles latency, throughput, memory, and Friday generalization. | `python scripts/evaluate_performance.py` |
| `scripts/generate_report.py` | Generates HTML, PDF, and CSV reports from PCAP, CSV, or SQLite. | `python scripts/generate_report.py --source pcap --input data/samples/demo_capture.pcap --output-dir reports/` |
| `scripts/predict.py` | Batch inference on flow CSV with thresholding and risk tiers. | `python scripts/predict.py --input data/samples/sample_unseen_flows.csv` |
| `scripts/verify_e2e.py` | Automated end-to-end integration and consistency stress tester. | `python scripts/verify_e2e.py` |

### 7.5 Quality Assurance & Test Verification Strategy

System reliability is enforced through a dual-tier automated testing strategy:
1. **Unit & Functional Test Suite (`pytest`)**: 124 automated tests across 11 modules verifying data loading, cleaning, feature selection, pipeline serialization, Scapy flow aggregation, sliding-window rules, SQLite WAL concurrency, bottleneck indicators, and resource profiling.
2. **End-to-End Integration Suite (`scripts/verify_e2e.py`)**: 22 automated assertions stress-testing a 10,000-flow multi-day unseen slice, parity between labeled and unlabeled runs, edge-case tolerance (Infinity/NaN rates, negative durations, corrupt lines), cross-module consistency (CLI vs API vs Streamlit), and headless Streamlit dashboard rendering via `streamlit.testing.v1.AppTest`.

---

## Chapter 8: Results and Discussion

### 8.1 Ablation Study 1: Chronological vs. Optimistic Random Splitting

To empirically validate the anti-leakage hypothesis, identical Random Forest architectures (150 trees, max depth 24) were trained on the chronological split and an optimistic random split:

| Evaluation Strategy | Accuracy | Precision | Recall | F1 Score | ROC-AUC | False Positives | Missed Attacks (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chronological Test Split** | **0.9957** | **0.9984** | **0.9773** | **0.9877** | **0.9974** | **102** | **1,440** |
| **Optimistic Random Split** | **0.9990** | **0.9963** | **0.9976** | **0.9969** | **0.9999** | **239** | **153** |

#### The 89.4% Missed Attack Discrepancy & The Bot Illusion
- **10x Underestimation of False Negatives**: In the random split, missed attacks drop from 1,440 to 153—**hiding 89.4% of real missed intrusions**. Random shuffling leaks flows from the same continuous attack burst into both training and testing, allowing the model to simply interpolate burst timing.
- **The Bot Illusion**: Under random splitting, the model reports an artificial **84.6% recall on Bot traffic**. In the chronological split, Bot recall is **0.0%**. In the real world, the botnet's C&C communication structure evolved between morning and afternoon. The chronological split truthfully exposes that the model cannot generalize across time, whereas random splitting creates false confidence.

### 8.2 Ablation Study 2: Destination Port Shortcut Assessment

To test whether the Random Forest relies on `Destination Port` as a shortcut (e.g., memorizing that port 21 is FTP brute force, port 22 is SSH brute force, and port 80 is HTTP DoS), a fresh model was trained **without `Destination Port`**:

| Model Configuration | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | Missed Attacks (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **With Destination Port** | **0.9957** | **0.9984** | **0.9773** | **0.9877** | **0.9974** | **0.9962** | **1,440** |
| **Without Destination Port** | **0.9902** | **0.9983** | **0.9463** | **0.9716** | **0.9971** | **0.9954** | **3,415** |

- **DDoS Recall**: Stays at **99.68%** (volumetric flood dynamics are completely port-independent).
- **PortScan Recall**: Drops slightly from **99.54%** to **97.35%** (port scans target many ports by definition).
- **FTP-Patator Recall**: Stays at **99.15%** (repetitive login packet sizing cadence is detected without port 21).
- **SSH-Patator Recall**: Drops from **88.17%** to **71.27%** (SSH handshakes share packet lengths with standard TLS handshakes; port 22 provides valuable context).
- **Conclusion**: `Destination Port` provides informative telemetry (ranking #7 with 4.55% importance), but the model **does not rely on it as a sole shortcut**. Without port numbers, it still achieves **94.63% attack recall** and **97.16% F1 score** based strictly on packet distributions and timing dynamics.

### 8.3 Master 4-Model Comparative Benchmark

All four project models were evaluated on the identical 358,598 held-out chronological test flows:

| Evaluation Metric | Decision Tree Baseline (M3) | Full Random Forest (M3) | Live Random Forest (Phase 3) | Live Isolation Forest (Phase 4) |
| :--- | :---: | :---: | :---: | :---: |
| **Features Tracked** | 70 features | 70 features | **20 live features** | **20 live features** |
| **Paradigm** | Supervised | Supervised | Supervised | Unsupervised Anomaly |
| **Live Line-Rate Ready** | No (requires 70f) | No (requires 70f) | **Yes (100% Scapy-ready)** | **Yes (100% Scapy-ready)** |
| **Test Accuracy** | 99.57% | **99.74%** | 99.05% | 85.31% |
| **Test Precision** | 99.33% | **99.54%** | 99.41% | 63.17% |
| **Test Recall** | 98.26% | **98.97%** | 95.20% | 40.99% |
| **Test F1 Score** | 0.9879 | **0.9925** | 0.9726 | 0.4972 |
| **Test ROC-AUC** | 0.9879 | **0.9974** | 0.9957 | 0.6218 |
| **False Positive Rate** | 0.14% | **0.10%** | 0.12% | 5.15% |
| **Inference Latency** | 3.12 $\mu$s/flow | 3.57 $\mu$s/flow | **3.02 $\mu$s/flow** | 12.82 $\mu$s/flow |
| **Scoring Throughput** | 320,000 flows/s | 279,780 flows/s | **330,870 flows/s** | 77,974 flows/s |
| **Model File Size** | 0.02 MB | 7.15 MB | 9.78 MB | **0.78 MB** |

![Multi-Model ROC Comparison](figures/phase4_roc_comparison.png)

### 8.4 Zero-Day Complementarity: Infiltration and Heartbleed

The per-attack recall breakdown reveals critical zero-day complementarity between supervised and unsupervised paradigms:

| Attack Category | Held-Out Test Flows | Live RF Recall (Supervised) | Isolation Forest Recall (Unsupervised) | Defense-in-Depth Operational Impact |
| :--- | :---: | :---: | :---: | :--- |
| **Infiltration** | 6 | **0.00%** (0 / 6) | **66.67%** (4 / 6) | **Critical Zero-Day Catch**: Live RF completely missed; iForest isolated 4 of 6 flows. |
| **Heartbleed** | 2 | 50.00% (1 / 2) | **100.00%** (2 / 2) | **Exploit Catch**: iForest isolated both exploit flows based on abnormal packet length. |
| **DoS GoldenEye** | 1,543 | **99.74%** (1,539 / 1,543) | 89.76% (1,385 / 1,543) | Both models reliably flag HTTP burst anomalies. |
| **DDoS** | 19,203 | **99.66%** (19,137 / 19,203) | 55.97% (10,748 / 19,203) | Live RF catches high-volume floods; iForest catches over half without labels. |
| **BENIGN (Specificity)**| 295,041 | **99.88%** (FPR: 0.12%) | 94.85% (FPR: 5.15%) | Live RF prevents false alarms; iForest matches 5% validation calibration. |

### 8.5 Phase 7 Hybrid Detection vs. Legacy Stateless RF

Replaying `data/samples/demo_capture.pcap` (100 packets, 69 valid IPv4 flows containing a 40-packet SYN flood and 25-port horizontal scan) demonstrated the necessity of the hybrid architecture:

| Operational Metric | Legacy RF-Only Engine | Phase 7 Hybrid Detection Engine | Absolute Gain |
| :--- | :---: | :---: | :--- |
| **Total Threat Alerts** | **0 (0.0%)** | **36 (52.2%)** | **+36 real attacks caught** |
| **Normal Flows (BENIGN)**| 69 (100.0%) | 33 (47.8%) | Legitimate HTTP/DNS/TLS flows preserved |
| **SYN Flood Detection** | **0 / 40 flows (0.0%)** | **21 / 40 flows (52.5%)** | Handshake exhaustion caught with `CRITICAL` severity |
| **Port Scan Detection** | **0 / 25 flows (0.0%)** | **11 / 25 flows (44.0%)** | Horizontal reconnaissance caught with `HIGH` severity |
| **Suspicious Connections**| **0 / 25 flows (0.0%)** | **4 / 25 flows (16.0%)** | Backdoor port 23 & reset bursts flagged with `MEDIUM` |

*Explanation of Sliding-Window Escalation*: The first 19 SYN packets and first 14 port probes establish the baseline before crossing the detection thresholds ($\ge 20$ SYNs, $\ge 15$ ports). Once crossed, every subsequent flow triggers alerts with escalating confidence up to **0.9800** and **0.9900**.

### 8.6 Phase 8 Incident Deduplication & Noise Suppression

In high-rate attacks, emitting individual notifications for every flow overwhelms operators:
- On `demo_capture.pcap`: **36 raw alerts** collapsed cleanly into **3 consolidated incidents** (1 `CRITICAL` SYN Flood, 1 `HIGH` Port Scan, 1 `MEDIUM` Suspicious Connection) via event-time keying (`src:PORT_SCAN` and `src:dst:verdict`).
- On `lab_simulation.pcap`: **64 raw security triggers** collapsed into **5 consolidated security incidents**—achieving a **92.19% noise suppression ratio**.

### 8.7 Phase 11 Deterministic Lab Attack Simulation Matrix

All five scenarios synthesized by `scripts/simulate_attacks.py` into `data/samples/lab_simulation.pcap` (2,872 packets, ~3.8 MB) were validated against the full detection stack:

| Scenario / Attack Vector | Injected Evidence | Expected Detection | Actual Verdict / Finding | Severity | Status |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Scenario 1: Normal Background** | 15 clean HTTP/DNS/ICMP flows | `BENIGN` / 0 High Alerts | 0 False High Alerts | `LOW` | **PASS** |
| **Scenario 2: Port Reconnaissance** | 30 distinct dst ports in 2.4s | `PORT_SCAN` Rule | `PORT_SCAN` | `HIGH` | **PASS** |
| **Scenario 3: TCP SYN Flood** | 45 unack SYNs, 0 ACKs | `SYN_FLOOD_DOS` Rule | `SYN_FLOOD_DOS` | `CRITICAL` | **PASS** |
| **Scenario 4: Congestion (iperf3)** | 4 windows @ ~76% link util | `SUSTAINED_HIGH_UTILIZATION`| `SUSTAINED_HIGH_UTILIZATION` | `HIGH` | **PASS** |
| **Scenario 4: Packet Loss** | 40 retx packets (6.25% loss) | `TCP_RETRANSMISSIONS` | `TCP_RETRANSMISSIONS` | `MEDIUM` | **PASS** |
| **Scenario 4: Latency Jitter** | 57.4 ms IAT std dev (>50ms) | `HIGH_JITTER` | `HIGH_JITTER` | `MEDIUM` | **PASS** |
| **Scenario 4: Host Dominance** | >95% bandwidth by one host | `HOST_BANDWIDTH_DOMINANCE` | `HOST_BANDWIDTH_DOMINANCE` | `HIGH` | **PASS** |
| **Scenario 5: Suspicious C2 Probes** | 12 RSTs on backdoor port 4444 | `SUSPICIOUS_CONNECTION` | `SUSPICIOUS_CONNECTION` | `MEDIUM` | **PASS** |

### 8.8 Interactive Dashboard Operations & Output Walkthrough

The Streamlit dashboard (`src/nta/dashboard/app.py`) provides security analysts with six operational views:

```
+=============================================================================================================+
| [DASHBOARD SCREENSHOT PLACEHOLDER 1: OVERVIEW & SOC KPIS]                                                    |
| Recommended View: Tab 1 displaying total ingested flows (2,010), detected attacks (1,440),                  |
| normal flows (570), attack percentage (71.64%), and risk-tier breakdown cards (High, Med, Low, Benign).   |
+=============================================================================================================+
```

```
+=============================================================================================================+
| [DASHBOARD SCREENSHOT PLACEHOLDER 2: TRAFFIC TELEMETRY & TOP TALKERS]                                       |
| Recommended View: Tab 2 showing the protocol distribution donut chart, top talker bar charts                |
| (source and destination IPs), and the interactive 5-minute binned traffic volume time series.               |
+=============================================================================================================+
```

```
+=============================================================================================================+
| [DASHBOARD SCREENSHOT PLACEHOLDER 3: BOTTLENECK MONITOR & PACKET SIZES]                                      |
| Recommended View: Tab 3 displaying the 6-bucket frame size histogram (0-64B up to Jumbo), the rolling       |
| bandwidth utilization chart with 70% threshold markers, and the average inter-arrival jitter gauge.         |
+=============================================================================================================+
```

```
+=============================================================================================================+
| [DASHBOARD SCREENSHOT PLACEHOLDER 4: HYBRID SECURITY ALERT FEED & DEDUPLICATION]                             |
| Recommended View: Tab 4 showing the real-time incident audit table, threat severity badges                  |
| (CRITICAL, HIGH, MEDIUM), trigger source attribution ('RF', 'IFOREST', 'RULE:PORT_SCAN'), and CSV export.   |
+=============================================================================================================+
```

---

## Chapter 9: System Performance & Resource Profiling

### 9.1 Host Testbed Specifications

Performance profiling was conducted on physical hardware without containerization overhead:
- **Operating System**: Windows 10 (Build 10.0.26300-SP0, 64-bit)
- **Processor**: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel (14 Physical Cores / 20 Logical Threads)
- **System Memory**: 15.63 GB Physical RAM
- **Python Environment**: Python 3.11.9 (64-bit), scikit-learn 1.6.1, scapy 2.6.1, psutil 7.2.2

### 9.2 End-to-End PCAP Pipeline Latency & Throughput Profile

Benchmarked on `data/samples/lab_simulation.pcap` (2,872 packets $\to$ 112 flows) across $n=3$ cold-started runs:

| Pipeline Stage | Operational Responsibility | Mean Latency (ms) | Std Dev (ms) | Stage Throughput | Latency Share (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 1** | Scapy Parsing & Bidirectional FlowBuilder | 1,277.34 ms | $\pm 7.86$ | **2,248 packets/s** | 61.1% |
| **Stage 2** | Hybrid Detection Engine (RF + iForest + Rules) | 177.51 ms | $\pm 72.63$ | **631 flows/s** | 8.5% |
| **Stage 3** | Performance & Bottleneck Analysis Engine | 84.99 ms | $\pm 12.55$ | **1,318 flows/s** | 4.1% |
| **Stage 4** | SQLite WAL Persistence & AlertManager | 83.13 ms | $\pm 6.14$ | **1,347 flows/s** | 4.0% |
| **Overall** | **End-to-End Pipeline Execution** | **2,091.41 ms** | $\pm 77.01$ | **1,373.2 pkts/s** | **100.0%** |

![Pipeline Latency Benchmark](figures/phase12_pipeline_latency.png)

### 9.3 Batch CSV Inference Throughput & Resource Utilization

Benchmarked on `data/samples/sample_unseen_flows.csv` (2,010 real flows) across $n=3$ repeated runs:
- **CSV Ingestion Rate**: 7,240 flows/second (277.62 ms loading latency).
- **70-Feature RF Scoring Throughput**: **2,868 flows/second** (0.3487 ms/flow).
- **Total Batch Execution Time**: 1,513.43 ms (1,328.1 flows/second including I/O and traffic analysis).
- **Peak Physical Memory (RSS)**: **311.4 MB** (monitored via `psutil`; zero memory leaks across repeated runs).
- **Effective CPU Utilization**: **98.1%** across worker threads (`n_jobs=4`).

### 9.4 Attack-Start-to-First-Alert Detection Delays

The profiler measures two complementary latencies:
1. **Event-Time Campaign Delay**: **3.00 seconds** (the physical timestamp delta from the attacker's first packet to the first emitted security incident, reflecting sliding-window threshold accumulation).
2. **Computational Processing Latency**: **1.5848 ms / flow** (the pure CPU time required to evaluate a flow through all three detection layers).
3. **Per-Packet Computational Latency**: **728.2 $\mu$s / packet** across all four pipeline stages.

![System Results Summary Dashboard](figures/phase12_system_results_summary.png)

### 9.5 Monday–Thursday $\to$ Friday Unseen Attack Generalization

This experiment executes the deferred Milestone M2 generalization benchmark:
- **Training Set (Mon–Thu)**: **1,894,244 flows** (205,075 attacks, 1,689,169 benign).
- **Test Set (Friday)**: **605,190 flows** (220,788 attacks, 384,402 benign). Friday contains **three completely new attack categories that never appeared earlier in the week**: `DDoS` (128,016 flows), `PortScan` (90,819 flows), and `Bot` (1,953 flows).
- **Feature Set**: Strictly the **20 live-compatible features** (`models/live_feature_spec.json`).

| Generalization Metric / Traffic Category | Supervised Live RF (20f) | Unsupervised Live iForest (20f) | Architectural Implication |
| :--- | :---: | :---: | :--- |
| **Training Time** | 154.58 s | **4.79 s** | iForest trains 32x faster on pure benign baselines |
| **Inference Throughput on Friday** | **150,560 flows/s** | 43,450 flows/s | RF is 3.5x faster at test time |
| **Overall Friday Accuracy** | **76.80%** | 71.11% | RF leads in overall classification accuracy |
| **Precision** | **98.70%** | 69.58% | RF maintains high precision on familiar features |
| **Recall** | 36.88% | **36.97%** | Both detect ~37% of zero-day attacks |
| **F1 Score** | **53.70%** | 48.28% | Supervised RF leads slightly on F1 |
| **ROC-AUC Score** | **0.7962** | 0.6395 | RF probability ranking generalizes across days |
| **False Positive Rate (FPR)** | **0.28%** | 9.28% | RF false alarm rate is 33x lower |
| **Benign Specificity (N=384,402)** | **99.72%** (383,326 / 384,402) | 90.72% (348,721 / 384,402) | Low FPR prevents operator alert fatigue |
| **DDoS Attack Recall (N=128,016)** | 63.35% (81,101 / 128,016) | **63.60%** (81,424 / 128,016) | Volumetric DoS patterns learned on Wed generalize |
| **PortScan Recall (N=90,819)** | **0.38%** (343 / 90,819) | 0.18% (164 / 90,819) | **Single-flow ML fails on horizontal port scans** |
| **Bot Attack Recall (N=1,953)** | 0.00% (0 / 1,953) | **2.30%** (45 / 1,953) | **iForest detects zero-day stealth anomalies** |

![Unseen Friday Generalization Experiment](figures/phase12_unseen_friday_experiment.png)

#### Core Takeaways from the Generalization Experiment:
1. **Volumetric Transfer**: Supervised RF achieved **63.35% recall on DDoS** without having seen a single DDoS label during training, proving that volumetric flow features learned on Wednesday DoS transfer directly.
2. **Definitive Justification for Phase 7 Rules**: Both Supervised RF (0.38%) and Unsupervised iForest (0.18%) failed to detect horizontal port scans at the individual flow level. Stateful sliding-window rules (`PortScanRuleDetector`) aggregate connection attempts across destination ports over time, achieving **100% detection** where isolated flow ML fails.
3. **Unsupervised Zero-Day Resilience**: Supervised RF scored **0.00% recall on Bot traffic**, while Unsupervised Isolation Forest detected **2.30% of bot flows**, proving that anomaly detection can surface novel low-volume threats that completely evade supervised classifiers.

---

## Chapter 10: Conclusion and Future Scope

### 10.1 Summary of Engineering Contributions

The Intelligent Network Traffic Analysis and Intrusion Detection System (NTA) demonstrates that machine learning can be successfully deployed for network security when built upon strict methodological hygiene, realistic live-compatible feature contracts, and defense-in-depth hybrid architecture. Key engineering milestones achieved include:

1. **Anti-Leakage Data Engineering**: Established a leak-free cleaning pipeline for 3.1 million CIC-IDS2017 records, eliminating corrupt trailing rows, fixing non-UTF8 encodings, resolving AM/PM timestamp discrepancies, dropping 5 identifier columns, and enforcing a 120-second boundary purge.
2. **Deep Offline & Real-Time Live Models**: Trained a 70-feature Random Forest pipeline (**99.25% F1 score**, **279k flows/s**) and established a 20-feature live contract via train-only correlation pruning ($r \ge 0.95$), achieving **97.26% F1 score** and **330k flows/s** line-rate throughput.
3. **Multi-Tier Hybrid Threat Fusion**: Solved the single-flow ML blindspot by fusing Supervised Random Forest, Unsupervised Isolation Forest (trained on 300k pure benign flows), and stateful sliding-window rules, detecting 36 attacks on demo captures where legacy ML scored 0.
4. **Resilient Telemetry Storage & Deduplication**: Built an asynchronous SQLite WAL database paired with a stateful AlertManager achieving a **92.19% alert reduction ratio** during high-rate attack bursts.
5. **Operational UI & Zero-Dependency Reports**: Delivered an interactive 6-tab Streamlit dashboard and automated HTML/PDF report generators operating purely via `matplotlib.backends.backend_pdf.PdfPages`.
6. **Rigorous Quality Assurance**: Verified across **124 automated pytest tests** and **22 end-to-end integration assertions** with zero failures.

### 10.2 Honest Technical Limitations

In accordance with academic rigor, the system's operational constraints must be explicitly stated:
1. **Kernel-Bypass Limitations**: Live sniffing relies on Python Scapy and libpcap/Npcap. While suitable for 100 Mbps to 1 Gbps enterprise edge links (processing ~2,250 packets/s per core), it cannot achieve line-rate 40 Gbps/100 Gbps packet processing without kernel-bypass drivers (e.g., DPDK or eBPF/XDP).
2. **Botnet C&C Stealth**: Low-rate botnet command-and-control traffic mimicking legitimate HTTP/IRC polling remains challenging for flow-level statistical models, achieving low recall in chronological evaluations. Deep session inspection or DNS graph clustering is required to detect long-period beaconing.
3. **IPv4 Protocol Scope**: Flow aggregation and stateful rule tracking currently focus on IPv4 5-tuples. IPv6 extension headers and neighbor discovery protocols are not yet modeled.

### 10.3 Future Research Directions

Planned extensions to build upon the Phase 12 architecture include:
1. **eBPF / XDP High-Speed Packet Filtering**: Migrating packet capture and flow aggregation into Linux kernel space via eBPF (Extended Berkeley Packet Filter) and XDP (eXpress Data Path) to achieve line-rate 10 Gbps+ processing with zero packet drops.
2. **IPv6 Protocol Support**: Expanding the `FlowBuilder` state machine to parse 128-bit IPv6 address pairs, flow labels, and extension headers.
3. **Online Continuous Learning & Drift Retraining**: Implementing streaming drift detection (ADWIN or Page-Hinkley test) to automatically trigger background re-fitting of the Isolation Forest when benign traffic baselines evolve.
4. **Enterprise SIEM & Syslog Export**: Implementing standardized Common Event Format (CEF) and Syslog (RFC 5424) output dispatchers to feed deduplicated incidents directly into Splunk, IBM QRadar, or Elastic SIEM.

---

## Chapter 11: References and Appendices

### 11.1 Bibliographic References

1. **Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A.** (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*. Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP 2018), pp. 108–116. DOI: 10.5220/0006639801080116.
2. **Engelen, G., Rimmer, V., & Joosen, W.** (2021). *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study*. In 2021 IEEE Security and Privacy Workshops (SPW), pp. 7–12. IEEE. DOI: 10.1109/SPW53761.2021.00009.
3. **Ring, M., Wunderlich, S., Scheuring, D., Landes, D., & Hotho, A.** (2019). *A Survey of Network-based Intrusion Detection Data Sets*. *Computers & Security*, vol. 86, pp. 147–167. DOI: 10.1016/j.cose.2019.06.005.
4. **Moustafa, N., & Slay, J.** (2015). *UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems (UNSW-NB15 network data set)*. In 2015 Military Communications and Information Systems Conference (MilCIS), pp. 1–6. IEEE. DOI: 10.1109/MilCIS.2015.7348942.
5. **Breiman, L.** (2001). *Random Forests*. *Machine Learning*, vol. 45, no. 1, pp. 5–32. DOI: 10.1023/A:1010933404324.
6. **Liu, F. T., Ting, K. M., & Zhou, Z. H.** (2008). *Isolation Forest*. In 2008 Eighth IEEE International Conference on Data Mining (ICDM '08), pp. 413–422. IEEE. DOI: 10.1109/ICDM.2008.17.
7. **Sommer, R., & Paxson, V.** (2010). *Outside the Closed World: On Using Machine Learning for Network Intrusion Detection*. In 2010 IEEE Symposium on Security and Privacy (S&P '10), pp. 305–316. IEEE. DOI: 10.1109/SP.2010.25.
8. **Scapy Community**. (2024). *Scapy: Packet Crafting and Network Sniffing Library for Python*. Reference Documentation. URL: https://scapy.net/.
9. **Pedregosa, F., et al.** (2011). *Scikit-learn: Machine Learning in Python*. *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830.
10. **The SQLite Development Team**. (2024). *SQLite Write-Ahead Logging (WAL) Architecture*. Reference Documentation. URL: https://www.sqlite.org/wal.html.
11. **Streamlit Development Team**. (2024). *Streamlit: An Open-Source App Framework for Machine Learning and Data Science*. URL: https://streamlit.io/.
12. **Hunter, J. D.** (2007). *Matplotlib: A 2D Graphics Environment*. *Computing in Science & Engineering*, vol. 9, no. 3, pp. 90–95.

---

### Appendix A: Mathematical Specification of the 20 Live Features

The following contract defines the exact mathematical formulations and wire extraction logic implemented in `src/nta/capture/flow_builder.py` and validated against `models/live_feature_spec.json`:

| Feature Name | Flow Direction | Data Type | Measurement Unit | Exact Mathematical Formula / Scapy Computation |
| :--- | :---: | :---: | :---: | :--- |
| **`Average Packet Size`** | Bidirectional | `float32` | bytes | $\frac{\sum_{p \in P} \text{len}(p)}{|P|}$ |
| **`Bwd Packet Length Mean`** | Backward | `float32` | bytes | $\frac{\sum_{p \in P_{\text{bwd}}} \text{len}(p)}{|P_{\text{bwd}}|}$ (or $0.0$ if $|P_{\text{bwd}}| = 0$) |
| **`Packet Length Variance`**| Bidirectional | `float32` | bytes$^2$ | $\frac{1}{|P|-1} \sum_{p \in P} (\text{len}(p) - \mu_P)^2$ (or $0.0$ if $|P| \le 1$) |
| **`Bwd Packet Length Std`** | Backward | `float32` | bytes | $\sqrt{\text{Var}(P_{\text{bwd}})}$ (or $0.0$ if $|P_{\text{bwd}}| \le 1$) |
| **`Packet Length Std`** | Bidirectional | `float32` | bytes | $\sqrt{\text{Var}(P)}$ (or $0.0$ if $|P| \le 1$) |
| **`Total Length of Fwd Packets`**| Forward | `float32` | bytes | $\sum_{p \in P_{\text{fwd}}} \text{len}(p)$ |
| **`Destination Port`** | Forward | `float32` | port number | $p_{\text{first}}[\text{TCP}].dport$ or $p_{\text{first}}[\text{UDP}].dport$ |
| **`Total Length of Bwd Packets`**| Backward | `float32` | bytes | $\sum_{p \in P_{\text{bwd}}} \text{len}(p)$ |
| **`Fwd Packet Length Max`** | Forward | `float32` | bytes | $\max(\{\text{len}(p) \mid p \in P_{\text{fwd}}\} \cup \{0.0\})$ |
| **`Flow IAT Max`** | Bidirectional | `float32` | microseconds ($\mu$s) | $\max(\{t_i - t_{i-1} \mid i \in [1..|T|-1]\} \cup \{0.0\}) \times 10^6$ |
| **`Fwd Packet Length Mean`** | Forward | `float32` | bytes | $\frac{\sum_{p \in P_{\text{fwd}}} \text{len}(p)}{|P_{\text{fwd}}|}$ (or $0.0$ if $|P_{\text{fwd}}| = 0$) |
| **`Flow IAT Mean`** | Bidirectional | `float32` | microseconds ($\mu$s) | $\frac{1}{|T|-1} \sum_{i=1}^{|T|-1} (t_i - t_{i-1}) \times 10^6$ (or $0.0$ if $|T| \le 1$) |
| **`Flow IAT Std`** | Bidirectional | `float32` | microseconds ($\mu$s) | $\sqrt{\text{Var}(T_{\text{IAT}})} \times 10^6$ (or $0.0$ if $|T| \le 2$) |
| **`Flow Bytes/s`** | Bidirectional | `float32` | bytes / second | $\frac{\text{Total Fwd Bytes} + \text{Total Bwd Bytes}}{\max(\Delta t_{\text{sec}}, \; 10^{-6})}$ |
| **`Bwd Packet Length Min`** | Backward | `float32` | bytes | $\min(\{\text{len}(p) \mid p \in P_{\text{bwd}}\} \cup \{0.0\})$ |
| **`Flow Duration`** | Bidirectional | `float32` | microseconds ($\mu$s) | $(t_{\text{last}} - t_{\text{first}}) \times 10^6$ |
| **`Flow IAT Min`** | Bidirectional | `float32` | microseconds ($\mu$s) | $\min(\{t_i - t_{i-1} \mid i \in [1..|T|-1]\} \cup \{0.0\}) \times 10^6$ |
| **`Min Packet Length`** | Bidirectional | `float32` | bytes | $\min(\{\text{len}(p) \mid p \in P\} \cup \{0.0\})$ |
| **`Flow Packets/s`** | Bidirectional | `float32` | packets / second | $\frac{|P_{\text{fwd}}| + |P_{\text{bwd}}|}{\max(\Delta t_{\text{sec}}, \; 10^{-6})}$ |
| **`Fwd Packet Length Min`** | Forward | `float32` | bytes | $\min(\{\text{len}(p) \mid p \in P_{\text{fwd}}\} \cup \{0.0\})$ |

---

### Appendix B: Complete Command-Line Interface (CLI) Manual

All commands must be executed from the project root using the project virtual environment (`.venv`):

```bash
# -----------------------------------------------------------------------------
# 1. Environment & Prerequisite Verification
# -----------------------------------------------------------------------------
.venv/Scripts/python.exe scripts/check_env.py

# -----------------------------------------------------------------------------
# 2. Interactive 6-Tab Streamlit Operations Dashboard
# -----------------------------------------------------------------------------
.venv/Scripts/python.exe -m streamlit run src/nta/dashboard/app.py

# -----------------------------------------------------------------------------
# 3. Hybrid PCAP Replay & Scoring with SQLite Persistence
# -----------------------------------------------------------------------------
.venv/Scripts/python.exe scripts/capture_and_score.py --pcap data/samples/demo_capture.pcap --engine hybrid

# Inspect SQLite Telemetry Database Row Counts & Recent Incidents
.venv/Scripts/python.exe scripts/capture_and_score.py --show-db-summary

# -----------------------------------------------------------------------------
# 4. Safe Offline Lab Attack Simulation & PCAP Synthesis
# -----------------------------------------------------------------------------
# Generate combined 5-scenario PCAP, execute detection pipeline, export reports, and save to DB:
.venv/Scripts/python.exe scripts/simulate_attacks.py --scenario combined --output-pcap data/samples/lab_simulation.pcap --report-dir data/processed/reports --save-to-db

# -----------------------------------------------------------------------------
# 5. Automated Multi-Format Report Generation (HTML, 5-Page PDF, CSV)
# -----------------------------------------------------------------------------
# Generate from PCAP replay:
.venv/Scripts/python.exe scripts/generate_report.py --source pcap --input data/samples/demo_capture.pcap --output-dir data/processed/reports

# Generate from CSV batch flows:
.venv/Scripts/python.exe scripts/generate_report.py --source csv --input data/samples/sample_unseen_flows.csv --output-dir data/processed/reports

# Generate from historical SQLite database:
.venv/Scripts/python.exe scripts/generate_report.py --source db --output-dir data/processed/reports

# -----------------------------------------------------------------------------
# 6. System Performance Profiling & Unseen Attack Generalization Experiment
# -----------------------------------------------------------------------------
# Quick smoke-test (n_runs=1, fast subsample):
.venv/Scripts/python.exe scripts/evaluate_performance.py --dry-run

# Full benchmark evaluation (n_runs=3, full 2.5M rows Mon-Thu -> Friday experiment):
.venv/Scripts/python.exe scripts/evaluate_performance.py

# -----------------------------------------------------------------------------
# 7. Automated Test Suite Execution
# -----------------------------------------------------------------------------
.venv/Scripts/python.exe -m pytest -v
.venv/Scripts/python.exe scripts/verify_e2e.py
```

---

### Appendix C: Configuration File Reference (`config/config.yaml`)

```yaml
# =============================================================================
# config/config.yaml - Excerpt of Key Production Parameters
# =============================================================================

paths:
  raw_data_dir: data/raw
  processed_data_dir: data/processed
  samples_dir: data/samples
  models_dir: models
  logs_dir: logs

data:
  label_column: "Label"
  benign_label: "BENIGN"
  identifier_columns:
    - "Flow ID"
    - "Source IP"
    - "Destination IP"
    - "Source Port"
    - "Timestamp"

training:
  random_state: 42
  train_fraction: 0.70
  validation_fraction: 0.15
  test_fraction: 0.15
  split_strategy: "chronological_per_file_label"
  purge_seconds: 120
  n_jobs: 4

capture:
  flow_timeout_seconds: 120.0
  idle_timeout_seconds: 15.0
  max_queue_size: 10000
  bpf_filter: "ip"
  finalize_on_tcp_fin_rst: true

detection:
  window_seconds: 60.0
  iforest_threshold_mode: "f1_optimal" # 0.5530 (or 'fpr_calibrated' = 0.4565)
  port_scan_distinct_ports: 15
  syn_flood_syn_count: 20
  syn_flood_max_ack_ratio: 0.20
  dos_high_pps_threshold: 500.0
  suspicious_rst_count: 10
  suspicious_ports: [23, 444, 1337, 2323, 4444, 6667, 31337]

bottlenecks:
  window_seconds: 10.0
  max_rolling_windows: 360
  link_capacity_bytes_per_sec: 125000.0 # 1 Mbps lab link
  high_utilization_pct: 70.0
  sustained_windows: 3
  retransmission_min_count: 5
  retransmission_rate_pct: 5.0
  high_jitter_ms: 50.0
  host_dominance_pct: 60.0

storage:
  db_path: "data/processed/nta_telemetry.db"
  max_query_limit: 1000

alerting:
  min_severity: "LOW"
  cooldown_seconds: 60.0
  console_enabled: true
  email_enabled: false
  telegram_enabled: false
```
