# Phase 6: Traffic Analysis Expansion & Bottleneck Detection Engine

This technical report details the architecture, mathematical definitions, rolling-window engine, and empirical evaluation for **Phase 6: Traffic Analysis Expansion & Bottleneck Detection Engine**.

All metrics, bucket distributions, and bottleneck findings in this document were empirically produced by running `detect_bottlenecks` on `data/samples/demo_capture.pcap` and `data/samples/sample_unseen_flows.csv`.

---

## 1. Executive Summary & Problem Formulation

In addition to identifying cyber intrusions and malicious payloads (Phases 3, 4, 5, and 7), production network operations centers (NOCs) require continuous monitoring of **network health, link saturation, and transport degradation**:

1. **Bandwidth Saturation & Congestion**: Sustained high link utilization degrades application responsiveness, increases queueing delays, and induces tail-drop packet loss.
2. **Transport Layer Packet Loss**: High TCP retransmission rates indicate faulty physical cabling, congested intermediate buffers, or asymmetric routing issues.
3. **Latency Variance (Jitter)**: Excessive inter-arrival time standard deviation disrupts real-time voice (VoIP), video streaming, and latency-sensitive microservices.
4. **Bandwidth Monopolization**: Rogue endpoints, misconfigured backups, or data exfiltration attempts consume an unfair share of total network capacity, starving other hosts.
5. **Frame Size Profiling**: Network frame size distribution reveals the structural balance between control-plane signaling (tiny frames) and bulk data transfers (MTU/Jumbo frames).

---

## 2. Rolling-Window Architecture & Configurable Thresholds

The `RollingWindowTracker` processes flows into discrete event-time rolling window buckets (default: $\Delta t = 10.0\text{ seconds}$, stored in a bounded `collections.deque(maxlen=360)` covering up to 1 hour of network history).

### Configurable Parameters (`config/config.yaml`)

| Configuration Key | Default Value | Unit | Engineering Description |
| :--- | :---: | :---: | :--- |
| `window_seconds` | `10.0` | seconds | Discrete event-time bucket duration for rolling-window metrics. |
| `max_rolling_windows` | `360` | count | Bounded deque capacity (360 windows $\times$ 10s = 1 hour). |
| `link_capacity_bytes_per_sec` | `1250000.0` | Bytes/s | Reference 10 Mbps link (1.25 MB/s); adjustable to 100 Mbps or 1 Gbps. |
| `high_utilization_pct` | `70.0` | % | Utilization threshold above which a window is considered congested. |
| `sustained_windows` | `3` | count | Consecutive windows required to flag sustained congestion ($3 \times 10\text{s} = 30\text{s}$). |
| `retransmission_min_count` | `5` | packets | Minimum retransmitted TCP packets in a window to flag transport degradation. |
| `retransmission_rate_pct` | `5.0` | % | Minimum percentage of retransmitted packets relative to total packets in window. |
| `high_jitter_ms` | `50.0` | ms | High packet inter-arrival time standard deviation threshold. |
| `host_dominance_pct` | `60.0` | % | Single Source IP bandwidth share threshold triggering dominance alert. |
| `host_dominance_min_bytes` | `10000` | bytes | Minimum total bytes transferred to qualify for dominance evaluation. |

---

## 3. Mathematical Definitions of the 4 Bottleneck Indicators

### Indicator 1: Sustained High Link Utilization (`SUSTAINED_HIGH_UTILIZATION`)
For window $w_i$, link utilization is defined as:
$$\text{bytes\_per\_sec}_i = \frac{\sum_{f \in w_i} \text{bytes}_f}{\Delta t}, \quad \text{utilization\_pct}_i = \min\left(100.0, \; \frac{\text{bytes\_per\_sec}_i}{C_{\text{link}}} \times 100.0\right)$$
A bottleneck finding is triggered when:
$$\exists \text{ consecutive sequence } (w_i, w_{i+1}, \dots, w_{i+k-1}) \text{ with } k \ge \text{sustained\_windows} \quad \text{such that} \quad \forall j, \; \text{utilization\_pct}_j \ge \text{high\_utilization\_pct}$$
- **Severity**: `CRITICAL` if peak utilization $\ge 90.0\%$; `HIGH` otherwise.

### Indicator 2: Elevated TCP Retransmissions (`TCP_RETRANSMISSIONS`)
In Phase 5 Scapy flow capture, `FlowBuilder` tracks sequence numbers and payload lengths:
$$\text{retrans\_rate\_pct}_i = \frac{\sum_{f \in w_i} \text{TCP\_Retransmissions}_f}{\sum_{f \in w_i} \text{Total\_Packets}_f} \times 100.0$$
Triggered when $\sum \text{Retransmissions} \ge \text{retransmission\_min\_count}$ AND $\text{retrans\_rate\_pct} \ge \text{retransmission\_rate\_pct}$.
- **Severity**: `HIGH` if rate $\ge 15.0\%$; `MEDIUM` otherwise.
- **Graceful Degradation**: Skips cleanly if the dataset lacks TCP sequence metadata (e.g. offline CIC-IDS2017 CSVs).

### Indicator 3: High Inter-Arrival Jitter (`HIGH_JITTER`)
Jitter measures the standard deviation of packet inter-arrival times (IATs) converted from microseconds to milliseconds:
$$\text{jitter\_ms}_f = \frac{\text{Flow IAT Std}_f}{1000.0}, \quad \text{avg\_jitter\_ms}_i = \frac{1}{|w_i|} \sum_{f \in w_i} \text{jitter\_ms}_f$$
Triggered when $\text{avg\_jitter\_ms}_i \ge \text{high\_jitter\_ms}$.
- **Severity**: `HIGH` if $\text{avg\_jitter\_ms} \ge 2.0 \times \text{high\_jitter\_ms}$; `MEDIUM` otherwise.

### Indicator 4: Single-Host Bandwidth Dominance (`HOST_BANDWIDTH_DOMINANCE`)
For each active Source IP $H$:
$$\text{host\_share\_pct}(H) = \frac{\sum_{f \in \text{flows}, \, \text{src}(f)=H} \text{bytes}_f}{\sum_{f \in \text{flows}} \text{bytes}_f} \times 100.0$$
Triggered when $\text{host\_share\_pct}(H) \ge \text{host\_dominance\_pct}$ AND $\text{total\_bytes} \ge \text{host\_dominance\_min\_bytes}$.
- **Severity**: `HIGH` if share $\ge 80.0\%$; `MEDIUM` otherwise.

---

## 4. Packet Size Distribution Bucketing

Each flow is categorized by its mean packet size ($\text{Average Packet Size} = \frac{\text{Total Bytes}}{\text{Total Packets}}$) into 6 standard networking buckets:

| Size Bucket | Byte Range | Typical Network Traffic Types |
| :--- | :---: | :--- |
| **`0-64 B (Control/Tiny)`** | $0 \le x \le 64$ | TCP ACKs, SYN/FIN/RST control frames, ARP, keep-alives |
| **`65-256 B (Small)`** | $64 < x \le 256$ | DNS queries/responses, NTP, TLS handshakes, Telnet/SSH keystrokes |
| **`257-512 B (Medium)`** | $256 < x \le 512$ | HTTP GET requests, small JSON API payloads, SNMP |
| **`513-1024 B (Large)`** | $512 < x \le 1024$ | HTTP response headers, database query results, certificate chains |
| **`1025-1500 B (MTU)`** | $1024 < x \le 1500$ | Standard Ethernet MTU bulk data transfers (file downloads, media streams) |
| **`>1500 B (Jumbo)`** | $x > 1500$ | Data center Jumbo frames (e.g. 9000 bytes for SAN, iSCSI, NFS) |

---

## 5. Empirical Verification & Real Execution Results

### A. Live / Synthetic Capture: `data/samples/demo_capture.pcap`
Executed via:
```bash
python scripts/capture_and_score.py --pcap data/samples/demo_capture.pcap --engine hybrid
```

#### Performance Summary:
- **Total Valid IPv4 Flows**: 69
- **Peak Bandwidth Throughput**: **431.80 B/s** (0.42 KB/s)
- **Peak Link Utilization**: **0.0%** of reference 10 Mbps link
- **Average Inter-Arrival Jitter**: **10.10 ms**
- **Total TCP Retransmissions**: **0 packets**
- **Detected Bottleneck Findings**: **0 detected** (link is clean; no saturation or packet drops)

#### Packet Size Distribution:
| Packet Size Bucket | Flow Count | Share (%) | Attack Flows |
| :--- | :---: | :---: | :---: |
| **`0-64 B (Control/Tiny)`** | 68 | 98.5% | 0 |
| **`65-256 B (Small)`** | 1 | 1.4% | 0 |
| **`257-512 B (Medium)`** | 0 | 0.0% | 0 |
| **`513-1024 B (Large)`** | 0 | 0.0% | 0 |
| **`1025-1500 B (MTU)`** | 0 | 0.0% | 0 |
| **`>1500 B (Jumbo)`** | 0 | 0.0% | 0 |

*Diagnostic Note:* 98.5% of flows in the demo capture fall into the 0–64 B control bucket because the 40-packet SYN flood and 25-port probe scans consist of single TCP SYN/RST packets without application payloads.

---

### B. Offline Dataset: `data/samples/sample_unseen_flows.csv`
Executed via:
```python
from nta.analysis.bottlenecks import detect_bottlenecks
from nta.data.loader import read_csv_robust
from nta.models.inference import predict_flows

res = predict_flows(read_csv_robust("data/samples/sample_unseen_flows.csv"))
out = detect_bottlenecks(res.predictions_df)
```

#### Performance Summary:
- **Total Valid Flows**: 2,010
- **Total Rolling Windows (10s buckets)**: 350
- **Peak Bandwidth Throughput**: **789,180.00 B/s** (770.68 KB/s)
- **Peak Link Utilization**: **63.13%** of reference 10 Mbps link
- **Overall Average Jitter**: 0.00 ms (omitted in raw dataset)
- **Total TCP Retransmissions**: 0 packets (graceful degradation: skipped)
- **Detected Bottleneck Findings**: **1 finding detected**

#### Packet Size Distribution:
| Packet Size Bucket | Flow Count | Share (%) | Attack Flows |
| :--- | :---: | :---: | :---: |
| **`0-64 B (Control/Tiny)`** | 1,233 | 61.34% | 896 |
| **`65-256 B (Small)`** | 369 | 18.36% | 204 |
| **`257-512 B (Medium)`** | 113 | 5.62% | 72 |
| **`513-1024 B (Large)`** | 206 | 10.25% | 182 |
| **`1025-1500 B (MTU)`** | 75 | 3.73% | 72 |
| **`>1500 B (Jumbo)`** | 14 | 0.70% | 14 |

#### Detected Bottleneck Finding Details:
- **Indicator**: `HOST_BANDWIDTH_DOMINANCE`
- **Severity**: `HIGH`
- **Entity**: `172.16.0.1`
- **Metric Value**: **81.75%** (Threshold: 60.0%)
- **Diagnostic Finding**: `Host bandwidth dominance: 172.16.0.1 consumed 14,906,869 bytes (81.8% of overall network traffic)`

---

## 6. Verification & Test Suite Integrity

The complete project test suite (`pytest -v`) was executed:
- **64 existing tests passed** (including Phase 3 Live RF, Phase 4 Isolation Forest, Phase 5 Scapy capture, and Phase 7 Hybrid Detection Engine).
- **6 new Phase 6 tests passed** in `tests/test_bottlenecks.py` (packet size distribution, sustained utilization, TCP retransmissions, high jitter, host dominance, and CSV graceful degradation).
- **Total: 70 tests passed in 24.31s with 0 failures.**
