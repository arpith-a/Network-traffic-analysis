# Live-Compatible Feature Selection, Contract Specification, and Benchmark

## 1. Executive Summary & Rationale

In the MVP (Milestones M0–M7), the Random Forest intrusion detection pipeline was trained across **70 flow features** extracted by the offline Java-based `CICFlowMeter` tool. While this achieved an impressive test F1 score of **0.9925**, deploying all 70 features into a real-time live packet-capture engine (Phase 5 using Scapy) presents critical engineering bottlenecks:

1. **Computational Overhead at Line Rate**: Several CICFlowMeter features (e.g., active/idle burst state machines, subflow packet windows, forward/backward bulk transmission metrics) require tracking complex multi-tier state machines per flow. Attempting to compute all 70 features live in Python/Scapy would lead to packet buffer overflows and dropped packets under high network loads.
2. **Ambiguous or Unreliable Wire Semantics**: Features such as `Init_Win_bytes_forward`, `min_seg_size_forward`, and bulk rates depend heavily on specific TCP stack configurations and OS-level socket options that may be absent, zeroed, or stripped by network address translation (NAT) and middleboxes.
3. **Severe Collinearity**: Offline flow meters extract dozens of mathematically redundant variations of the same underlying metric (e.g., `Packet Length Mean` vs. `Average Packet Size` with Pearson $r = 0.9980$, or forward packet count vs. backward packet count with $r = 0.9997$).

**Post-MVP Phase 3 Objective**: Establish a compact, computationally lightweight contract of **20 live-compatible features** that can be extracted cleanly from raw IP/TCP/UDP packet headers and inter-arrival timestamps. By performing train-only correlation filtering and Random Forest feature importance ranking, we train a dedicated live model (`rf_live_pipeline.joblib`) that maintains **97.26% F1 score** and **99.57% ROC-AUC** while increasing inference throughput from **279,780 flows/sec to 330,870 flows/sec**.

---

## 2. Correlation Pruning Analysis ($r \ge 0.95$)

Feature selection was conducted with **zero data leakage**, computing Pearson correlation and feature importance rankings strictly on the chronological training split (1,724,646 flows). 

From an initial candidate pool of 31 live-computable features, pairwise absolute Pearson correlation identified 6 collinear clusters exceeding the cutoff threshold ($r \ge 0.95$). Redundancies were pruned by keeping the feature with the higher Random Forest importance score:

| Redundant Feature Dropped | Informative Feature Kept | Pearson $|r|$ | Decision Rationale |
| :--- | :--- | :--- | :--- |
| **Total Backward Packets** | **Total Fwd Packets** | 0.9997 | Forward packet count carries earlier visibility on flow initiation. |
| **Total Fwd Packets** | **Total Length of Bwd Packets** | 0.9981 | Total backward payload bytes carries higher diagnostic importance (0.03477 vs. 0.02465). |
| **Packet Length Mean** | **Average Packet Size** | 0.9980 | `Average Packet Size` carries higher RF importance (0.09165 vs. 0.05622) and simpler calculation (`total_bytes / total_packets`). |
| **Max Packet Length** | **Packet Length Std** | 0.9833 | Packet length standard deviation captures variance across the flow rather than a single outlier MTU packet. |
| **Bwd Packet Length Max** | **Bwd Packet Length Std** | 0.9826 | Dispersion of response packet sizes provides stronger discrimination against DoS flood bursts. |
| **Fwd Packet Length Std** | **Fwd Packet Length Max** | 0.9676 | Maximum forward request size identifies buffer injection and heavy probe packets. |

---

## 3. The 20 Selected Live Features & Mathematical Contract

The table below defines the final 20 features selected for the live model, ordered by their Random Forest importance rank on the training set, alongside their measurement units and Phase 5 Scapy extraction formulas:

| Rank | Feature Name | RF Importance | Unit | Flow Direction | Scapy Packet Extraction Formula |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | **Average Packet Size** | 0.091646 | bytes | Bidirectional | `sum(len(p) for p in all_pkts) / len(all_pkts)` |
| 2 | **Bwd Packet Length Mean** | 0.089698 | bytes | Backward | `mean([len(p) for p in bwd_pkts]) if bwd_pkts else 0.0` |
| 3 | **Packet Length Variance** | 0.086951 | bytes$^2$ | Bidirectional | `var([len(p) for p in all_pkts]) if len(all_pkts) > 1 else 0.0` |
| 4 | **Bwd Packet Length Std** | 0.082943 | bytes | Backward | `std([len(p) for p in bwd_pkts]) if len(bwd_pkts) > 1 else 0.0` |
| 5 | **Packet Length Std** | 0.076063 | bytes | Bidirectional | `std([len(p) for p in all_pkts]) if len(all_pkts) > 1 else 0.0` |
| 6 | **Total Length of Fwd Packets** | 0.063292 | bytes | Forward | `sum(len(p) for p in fwd_pkts)` |
| 7 | **Destination Port** | 0.060223 | port number | Forward | `pkt[TCP].dport if TCP in pkt else (pkt[UDP].dport if UDP in pkt else 0)` |
| 8 | **Total Length of Bwd Packets** | 0.034771 | bytes | Backward | `sum(len(p) for p in bwd_pkts)` |
| 9 | **Fwd Packet Length Max** | 0.030779 | bytes | Forward | `max([len(p) for p in fwd_pkts], default=0.0)` |
| 10 | **Flow IAT Max** | 0.022330 | microseconds | Bidirectional | `max([t[i] - t[i-1] for i in range(1, len(t))], default=0.0) * 1e6` |
| 11 | **Fwd Packet Length Mean** | 0.018145 | bytes | Forward | `mean([len(p) for p in fwd_pkts]) if fwd_pkts else 0.0` |
| 12 | **Flow IAT Mean** | 0.016120 | microseconds | Bidirectional | `mean([t[i] - t[i-1] for i in range(1, len(t))]) * 1e6 if len(t) > 1 else 0.0` |
| 13 | **Flow IAT Std** | 0.014415 | microseconds | Bidirectional | `std([t[i] - t[i-1] for i in range(1, len(t))]) * 1e6 if len(t) > 2 else 0.0` |
| 14 | **Flow Bytes/s** | 0.013674 | bytes/sec | Bidirectional | `(total_fwd_bytes + total_bwd_bytes) / (duration_sec if duration_sec > 0 else 1e-6)` |
| 15 | **Bwd Packet Length Min** | 0.013113 | bytes | Backward | `min([len(p) for p in bwd_pkts], default=0.0)` |
| 16 | **Flow Duration** | 0.012337 | microseconds | Bidirectional | `(last_pkt_timestamp - first_pkt_timestamp) * 1e6` |
| 17 | **Flow IAT Min** | 0.011480 | microseconds | Bidirectional | `min([t[i] - t[i-1] for i in range(1, len(t))], default=0.0) * 1e6` |
| 18 | **Min Packet Length** | 0.010588 | bytes | Bidirectional | `min([len(p) for p in all_pkts], default=0.0)` |
| 19 | **Flow Packets/s** | 0.009787 | packets/sec | Bidirectional | `(total_fwd_pkts + total_bwd_pkts) / (duration_sec if duration_sec > 0 else 1e-6)` |
| 20 | **Fwd Packet Length Min** | 0.009771 | bytes | Forward | `min([len(p) for p in fwd_pkts], default=0.0)` |

### Phase 5 Flow Capture Conventions
- **5-Tuple Flow Definition**: `(Source IP, Destination IP, Source Port, Destination Port, Protocol)`.
- **Directionality Rule**: The first packet observed for a given 5-tuple establishes the **forward** direction. Any incoming packet matching the inverted endpoints `(Destination IP, Source IP, Destination Port, Source Port, Protocol)` is aggregated into the **backward** direction.
- **Timeouts**: Flow inactivity timeout = 120.0 seconds; maximum active flow duration = 1800.0 seconds (flows terminated after 30 minutes are emitted and re-keyed).

---

## 4. Benchmark: Full 70-Feature MVP Model vs. Compact Live Model

Both models were evaluated on the held-out chronological test set (358,598 flows from unseen days). All metrics reflect real execution on identical evaluation splits:

| Performance Metric | Full MVP Model (70 Features) | Compact Live Model (20 Features) | Delta / Tradeoff |
| :--- | :---: | :---: | :---: |
| **Feature Count** | 70 | 20 | **-71.4% feature reduction** |
| **Decision Threshold** | 0.25 (tuned) | 0.50 (tuned) | Simplified default threshold |
| **Accuracy** | 0.9974 | 0.9905 | -0.69% |
| **Precision** | 0.9954 | 0.9941 | -0.13% |
| **Recall** | 0.9897 | 0.9520 | -3.77% |
| **F1 Score** | **0.9925** | **0.9726** | **-1.99%** |
| **ROC-AUC** | 0.9974 | 0.9957 | -0.17% |
| **False Positive Rate (FPR)** | 0.00098 (0.098%) | 0.00121 (0.121%) | +0.023% false alarms |
| **Inference Latency** | 3.57 $\mu$s/flow | **3.02 $\mu$s/flow** | **15.4% faster scoring** |
| **Throughput** | 279,780 flows/sec | **330,870 flows/sec** | **+51,090 flows/sec (+18.3%)** |
| **Model Disk Size** | 7.15 MB | 9.78 MB | +2.63 MB (150 trees x 20 features) |

> **Key Takeaway**: Dropping 50 complex features cost less than 2% in F1 score while delivering an **18.3% increase in prediction throughput** and removing the need to compute complex TCP window/state metrics in real time.

---

## 5. Per-Attack-Type Detection Breakdown (Chronological Test Set)

Performance across individual attack families on the held-out chronological test set at the optimal threshold (0.50):

| Traffic Category | Traffic Type | Total Held-Out Flows | Detected as Attack | Missed / Benign | Detection Rate (Recall / Specificity) | Metric Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **BENIGN** | Normal | 295,041 | 358 | 294,683 | **99.88%** | False Alarm Rate: 0.12% |
| **DDoS** | Attack | 19,203 | 19,137 | 66 | **99.66%** | High-volume flood detected |
| **DoS GoldenEye** | Attack | 1,543 | 1,539 | 4 | **99.74%** | HTTP DoS detected |
| **DoS Hulk** | Attack | 25,928 | 23,568 | 2,360 | **90.90%** | Massive volume DoS detected |
| **DoS Slowhttptest** | Attack | 785 | 763 | 22 | **97.20%** | Slow-rate DoS detected |
| **DoS slowloris** | Attack | 807 | 663 | 144 | **82.16%** | Connection starvation detected |
| **FTP-Patator** | Attack | 702 | 696 | 6 | **99.15%** | Brute force detected |
| **PortScan** | Attack | 13,623 | 13,546 | 77 | **99.43%** | Port reconnaissance detected |
| **SSH-Patator** | Attack | 355 | 316 | 39 | **89.01%** | SSH brute force detected |
| **Web Attack - Brute Force**| Attack | 221 | 194 | 27 | **87.78%** | Web login brute force detected |
| **Web Attack - XSS** | Attack | 98 | 83 | 15 | **84.69%** | Cross-site scripting detected |
| **Heartbleed** | Attack | 2 | 1 | 1 | **50.00%** | Ultra-rare sample (2 total flows) |
| **Web Attack - Sql Injection** | Attack | 4 | 0 | 4 | **0.00%** | Ultra-rare sample (4 flows in test) |
| **Bot** | Attack | 280 | 0 | 280 | **0.00%** | Chronological day shift artifact |
| **Infiltration** | Attack | 6 | 0 | 6 | **0.00%** | Ultra-rare sample (6 flows in test) |

---

## 6. Artifact Inventory

All Phase 3 artifacts were written non-destructively alongside the existing MVP files:

- `src/nta/features/selection.py`: Core feature selection, correlation filtering, and contract builder functions.
- `models/rf_live_pipeline.joblib`: Serialized 20-feature production pipeline (SimpleImputer + RandomForestClassifier).
- `models/rf_live_metadata.json`: Complete training provenance, threshold sweeps, per-attack metrics, and full benchmark comparison.
- `models/live_feature_spec.json`: Machine-readable Phase 5 capture contract defining data types, units, and extraction logic.
- `tests/test_features.py`: Automated unit tests covering correlation detection, deterministic selection, contract schema, and pipeline prediction parity.
