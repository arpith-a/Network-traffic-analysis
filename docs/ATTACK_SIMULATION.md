# Safe Lab Attack Simulation & PCAP Synthesis Guide

> **[!CAUTION] ETHICAL COMPLIANCE & AUTHORIZATION WARNING**
> Network penetration testing, attack traffic synthesis, and port reconnaissance tools must **NEVER** be deployed against public, production, or unowned networks without prior written authorization. The attack generation modules (`src/nta/capture/simulator.py`) and CLI script (`scripts/simulate_attacks.py`) in this project are strictly designed for **offline PCAP synthesis**, isolated home laboratory testing, and academic benchmarking using private RFC 1918 subnets (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`). Zero live attack packets are transmitted to external internet networks.

---

## 1. Overview & Architecture

Post-MVP Phase 11 expands the Network Traffic Analyzer (NTA) with an offline, deterministic, reproducible network traffic and attack synthesizer. This enables researchers, engineers, and students to validate the entire detection stack—supervised machine learning, unsupervised anomaly detection, sliding-window rule detectors, bottleneck tracking, and telemetry alerting—without requiring live packet injection or root/Administrator privileges.

```
+---------------------------------------------------------------------------------------------+
|                           src/nta/capture/simulator.py                                      |
|                                                                                             |
|  +-----------------------+  +-----------------------+  +---------------------------------+  |
|  | Scenario 1: Normal    |  | Scenario 2: Port Scan |  | Scenario 3: SYN Flood           |  |
|  | - HTTP/HTTPS 3-way    |  | - 30 Distinct DstPorts|  | - 45 Ephemeral SYNs             |  |
|  | - DNS Query/Response  |  | - RST-ACK Closed Resp |  | - 0 ACKs (Unacknowledged)       |  |
|  | - ICMP Ping Pairs     |  | - SA/RST Stealth Probe|  | - Target Port 80                |  |
|  +-----------------------+  +-----------------------+  +---------------------------------+  |
|                                                                                             |
|  +--------------------------------------------------+  +---------------------------------+  |
|  | Scenario 4: Bandwidth Hog (iperf3 Congestion)    |  | Scenario 5: Suspicious Probe    |  |
|  | - 4 Rolling Windows (40s, >70% Link Utilization) |  | - Backdoor C2 (:4444)           |  |
|  | - 40 Duplicate Seq Retransmissions (>5% Loss)    |  | - 12 Immediate RST Responses    |  |
|  | - High Jitter Bursts (57.4ms Std Jitter >50ms)   |  |                                 |  |
|  | - Host Dominance (>95% Bandwidth Share)          |  +---------------------------------+  |
|  +--------------------------------------------------+                                       |
+---------------------------------------------------------------------------------------------+
                                       |
                     scapy.utils.wrpcap (Chronological Sort)
                                       v
                     data/samples/lab_simulation.pcap (~3.8 MB)
                                       |
                     run_pcap_hybrid_pipeline (FlowBuilder)
                                       |
       +-------------------------------+-------------------------------+
       v                                                               v
[Detection & Alerting]                                       [Performance Analysis]
- Supervised Random Forest                                   - Packet Size Distribution
- Unsupervised Isolation Forest                              - Rolling Window Utilization (10s)
- Stateful Sliding-Window Rules                              - TCP Retransmission Degradation
- AlertManager Deduplication                                 - Inter-Arrival Jitter Metrics
- SQLite WAL Persistence                                     - Top Host Dominance
```

---

## 2. Technical Attack & Traffic Scenario Breakdown

### Scenario 1: Normal Background Traffic
- **Client IP**: `192.168.10.15`
- **Gateway / DNS IP**: `192.168.10.1`
- **Internal Web Server**: `192.168.10.20`
- **Traffic Composition**:
  - **HTTP/HTTPS**: Full 3-way TCP handshake (`SYN` -> `SYN-ACK` -> `ACK`), HTTP request (`GET /page_i.html`), HTTP response (`200 OK`), and clean 4-way teardown (`FIN-ACK` / `ACK`).
  - **DNS**: UDP query on port 53 for `service{i}.corp.local` with corresponding valid DNS `A` record response.
  - **ICMP**: Ping Echo Request (Type 8) and Echo Reply (Type 0) pairs with identical identifier and sequence numbers.
- **Expected Verdict**: `BENIGN` across all flows. Zero false-positive `CRITICAL` or `HIGH` alerts.

### Scenario 2: Horizontal Reconnaissance Port Scan (nmap-style)
- **Attacker IP**: `172.16.10.50`
- **Target IP**: `192.168.10.20`
- **Mechanism**:
  - Attacker probes 30 distinct destination ports (`[21, 22, 23, 25, 53, 80, 110, 135, ..., 50002]`) within a compact 2.4-second window (interval: 80ms).
  - Open service ports (`80`, `443`) respond with `SYN-ACK`; attacker immediately terminates with `RST` (stealth SYN half-open scan).
  - Closed ports respond with standard `RST-ACK`.
- **Threshold Rule**: `port_scan_distinct_ports: 15` in 60-second sliding window.
- **Expected Verdict**: `PORT_SCAN` (Severity: `HIGH`, Confidence: `0.99`). AlertManager deduplicates 30 raw flow events into 1 concise security alert key `172.16.10.50:PORT_SCAN`.

### Scenario 3: TCP SYN Flood DoS (hping3-style)
- **Attacker IP**: `10.0.99.77`
- **Target IP**: `192.168.10.20:80`
- **Mechanism**:
  - 45 TCP SYN packets emitted from distinct ephemeral ports (`30000` to `30044`) at high rate (interval: 40ms, total duration: 1.8s).
  - Zero ACKs or completed handshakes (`ack_ratio = 0.0`).
- **Threshold Rule**: `syn_flood_syn_count: 20` and `syn_flood_max_ack_ratio: 0.20`.
- **Expected Verdict**: `SYN_FLOOD_DOS` (Severity: `CRITICAL`, Confidence: `0.98`). AlertManager suppresses raw burst into a single actionable alert key `10.0.99.77:192.168.10.20:SYN_FLOOD_DOS`.

### Scenario 4: Bandwidth Hog & Congestion (iperf3-style)
- **Hog IP**: `192.168.10.88`
- **Target IP**: `192.168.10.20:5201`
- **Reference Link Capacity**: `125,000 B/s` (1 Mbps reference lab capacity).
- **Duration**: 40 seconds (4 consecutive 10-second rolling windows).
- **Mechanism & Indicators**:
  1. **Sustained High Utilization**: All 4 consecutive windows transfer bulk 1400-byte MTU frames at ~95 KB/s (utilization: ~76.2% > 70.0% threshold). Exceeds `sustained_windows: 3` requirement, triggering `SUSTAINED_HIGH_UTILIZATION`.
  2. **TCP Retransmissions**: Window 2 injects 40 duplicate sequence packets with identical payloads. Resulting loss rate is 6.25% (40 / 640 packets), exceeding `retransmission_rate_pct: 5.0%` and `retransmission_min_count: 5`, triggering `TCP_RETRANSMISSIONS`.
  3. **High Inter-Arrival Jitter**: Window 3 sends traffic in 33 micro-bursts (20 packets @ 0.3ms interval followed by 270ms pause). Measured standard deviation of inter-arrival times is 57.4ms, exceeding `high_jitter_ms: 50.0ms`, triggering `HIGH_JITTER`.
  4. **Host Bandwidth Dominance**: Host `192.168.10.88` consumes >95% of aggregate network throughput (>3.7 MB total), exceeding `host_dominance_pct: 60.0%` and `host_dominance_min_bytes: 10,000`, triggering `HOST_BANDWIDTH_DOMINANCE`.

### Scenario 5: Suspicious C2 Probes
- **Client IP**: `192.168.10.45`
- **Target IP**: `10.0.50.9:4444` (flagged Metasploit/Meterpreter backdoor port).
- **Mechanism**:
  - 12 connection attempts to suspicious port 4444, each immediately met with `RST` flags from the receiver.
- **Threshold Rule**: `suspicious_ports: [..., 4444, ...]` and `suspicious_rst_count: 10`.
- **Expected Verdict**: `SUSPICIOUS_CONNECTION` (Severity: `MEDIUM`, Confidence: `0.75`).

---

## 3. Empirical Verification Matrix

Executing the combined suite through `scripts/simulate_attacks.py --scenario combined --output-pcap data/samples/lab_simulation.pcap --report-dir data/processed/reports`:

| Scenario / Attack Vector | Injected Evidence | Expected Detection | Actual Verdict / Finding | Severity | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Normal HTTP/DNS/ICMP** | 15 complete flows | `BENIGN` / 0 High Alerts | 0 False High Alerts | `LOW` | **PASS** |
| **Port Scan (30 ports)** | 30 distinct dst ports | `PORT_SCAN` Rule | `PORT_SCAN` | `HIGH` | **PASS** |
| **TCP SYN Flood (45 SYNs)**| 45 unack SYNs, 0 ACKs | `SYN_FLOOD_DOS` Rule | `SYN_FLOOD_DOS` | `CRITICAL` | **PASS** |
| **Suspicious C2 Probe** | 12 RSTs on port 4444 | `SUSPICIOUS_CONNECTION` | `SUSPICIOUS_CONNECTION` | `MEDIUM` | **PASS** |
| **Link Congestion** | 4 windows @ ~76% link | `SUSTAINED_HIGH_UTILIZATION`| `SUSTAINED_HIGH_UTILIZATION` | `HIGH` | **PASS** |
| **Packet Loss / Retrans** | 40 retx, 6.25% rate | `TCP_RETRANSMISSIONS` | `TCP_RETRANSMISSIONS` | `MEDIUM` | **PASS** |
| **Latency Jitter Variance**| 57.4ms IAT std dev | `HIGH_JITTER` | `HIGH_JITTER` | `MEDIUM` | **PASS** |
| **Host Dominance** | >95% bandwidth by one IP | `HOST_BANDWIDTH_DOMINANCE` | `HOST_BANDWIDTH_DOMINANCE` | `HIGH` | **PASS** |

### Alert Consolidation Efficiency
- **Raw Flow Alerts**: 64 raw security triggers.
- **Deduplicated Alerts Emitted**: 5 distinct consolidated alerts.
- **Noise Reduction**: **92.19% suppression rate**, preventing SOC analyst fatigue.

---

## 4. CLI Usage Guide

```bash
# Generate combined scenario PCAP and execute end-to-end verification with automated reports:
.venv/Scripts/python.exe scripts/simulate_attacks.py \
    --scenario combined \
    --output-pcap data/samples/lab_simulation.pcap \
    --report-dir data/processed/reports \
    --save-to-db

# Generate a specific scenario (e.g. port scan only):
.venv/Scripts/python.exe scripts/simulate_attacks.py \
    --scenario port_scan \
    --output-pcap data/samples/lab_port_scan.pcap

# Generate PCAP without running detection pipeline (fast synthesis):
.venv/Scripts/python.exe scripts/simulate_attacks.py \
    --scenario bandwidth_hog \
    --output-pcap data/samples/lab_congestion.pcap \
    --generate-only
```

---

## 5. Safe Isolated Lab Execution with Real Tools (Linux/VMs)

For students and lab practitioners wishing to test against live network interfaces using standard security tools, follow these instructions strictly within an **isolated virtual network** (e.g., VirtualBox Host-Only adapter or VMware private subnet):

### Lab Network Architecture
- **Target Host (NTA Analyzer + Web Server)**: `192.168.56.10`
- **Attacker Host (Kali Linux / Ubuntu VM)**: `192.168.56.20`
- **Subnet Mask**: `255.255.255.0` (VirtualBox `vboxnet0` or Docker bridge `172.20.0.0/16`)

### Safe Command Reference

#### 1. Normal Traffic Generation
```bash
# HTTP requests with curl
for i in {1..10}; do curl -s "http://192.168.56.10/" > /dev/null; sleep 0.5; done

# DNS queries
for i in {1..5}; do dig @192.168.56.1 service.local; sleep 0.3; done

# ICMP ping
ping -c 5 192.168.56.10
```

#### 2. Safe Port Scan (nmap)
```bash
# Fast SYN half-open scan across common ports
sudo nmap -sS -p 21,22,25,53,80,110,135,139,443,445,1433,3306,3389,8080,8443 192.168.56.10
```

#### 3. Safe SYN Flood Simulation (hping3)
```bash
# Controlled 30-packet SYN burst from random source ports
sudo hping3 -S -p 80 -c 30 -i u40000 --rand-source 192.168.56.10
```

#### 4. Controlled Bandwidth Hog & Congestion (iperf3)
```bash
# On Target Host (start receiver):
iperf3 -s -p 5201

# On Attacker/Client Host (generate 10-second UDP/TCP throughput):
iperf3 -c 192.168.56.10 -p 5201 -t 30 -b 10M
```
