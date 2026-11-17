# Dataset Notes — CIC-IDS2017

This document records the verified empirical findings from inspecting the raw CIC-IDS2017
dataset in milestone M1 via `scripts/inspect_dataset.py`.

---

## Source

* **Dataset:** CIC-IDS2017 (Canadian Institute for Cybersecurity, University of New Brunswick)
* **Variant:** **TrafficLabelling / GeneratedLabelledFlows** (contains raw flow metadata including Flow ID, Source IP, Destination IP, Source Port, Destination Port, Protocol, and Timestamp).
* **Reference URL:** <https://www.unb.ca/cic/datasets/ids-2017.html>
* **Source Paper Citation:** Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*. Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP 2018), 108-116.
* **Files Location:** `data/raw/TrafficLabelling/`

---

## Files Used

The dataset consists of 8 daily CSV files spanning Monday, July 3, 2017 to Friday, July 7, 2017:

| File Name | Size (MB) | Total Rows | Valid Rows | Encoding Used | Within-File Duplicates |
|---|---|---|---|---|---|
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 91.65 | 225,745 | 225,745 | utf-8 | 2 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 97.16 | 286,467 | 286,467 | utf-8 | 1 |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 71.89 | 191,033 | 191,033 | utf-8 | 2 |
| `Monday-WorkingHours.pcap_ISCX.csv` | 256.20 | 529,918 | 529,918 | utf-8 | 34 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 103.69 | 288,602 | 288,602 | utf-8 | 142 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 87.77 | 458,968 | 170,366 | latin-1 (byte `0x96`) | 288,601 (blank rows) |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | 166.60 | 445,909 | 445,909 | utf-8 | 4 |
| `Wednesday-workingHours.pcap_ISCX.csv` | 272.41 | 692,703 | 692,703 | utf-8 | 17 |
| **Total Across All Files** | **1,147.37** | **3,119,345** | **2,830,743** | — | **288,803** |

*Note: In `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`, exactly 288,602 trailing lines (lines 170,367 to 458,968) are empty commas with no data. Excluding these corrupt trailing lines leaves **2,830,743** valid network flow records.*

---

## Columns (Verified)

All 8 files contain the **exact same 85 columns in the exact same order**:

1. `Flow ID`
2. `Source IP`
3. `Source Port`
4. `Destination IP`
5. `Destination Port`
6. `Protocol`
7. `Timestamp`
8. `Flow Duration`
9. `Total Fwd Packets`
10. `Total Backward Packets`
11. `Total Length of Fwd Packets`
12. `Total Length of Bwd Packets`
13. `Fwd Packet Length Max`
14. `Fwd Packet Length Min`
15. `Fwd Packet Length Mean`
16. `Fwd Packet Length Std`
17. `Bwd Packet Length Max`
18. `Bwd Packet Length Min`
19. `Bwd Packet Length Mean`
20. `Bwd Packet Length Std`
21. `Flow Bytes/s`
22. `Flow Packets/s`
23. `Flow IAT Mean`
24. `Flow IAT Std`
25. `Flow IAT Max`
26. `Flow IAT Min`
27. `Fwd IAT Total`
28. `Fwd IAT Mean`
29. `Fwd IAT Std`
30. `Fwd IAT Max`
31. `Fwd IAT Min`
32. `Bwd IAT Total`
33. `Bwd IAT Mean`
34. `Bwd IAT Std`
35. `Bwd IAT Max`
36. `Bwd IAT Min`
37. `Fwd PSH Flags`
38. `Bwd PSH Flags`
39. `Fwd URG Flags`
40. `Bwd URG Flags`
41. `Fwd Header Length` *(duplicate column name #1)*
42. `Bwd Header Length`
43. `Fwd Packets/s`
44. `Bwd Packets/s`
45. `Min Packet Length`
46. `Max Packet Length`
47. `Packet Length Mean`
48. `Packet Length Std`
49. `Packet Length Variance`
50. `FIN Flag Count`
51. `SYN Flag Count`
52. `RST Flag Count`
53. `PSH Flag Count`
54. `ACK Flag Count`
55. `URG Flag Count`
56. `CWE Flag Count`
57. `ECE Flag Count`
58. `Down/Up Ratio`
59. `Average Packet Size`
60. `Avg Fwd Segment Size`
61. `Avg Bwd Segment Size`
62. `Fwd Header Length.1` *(duplicate column name #2, renamed by pandas)*
63. `Fwd Avg Bytes/Bulk`
64. `Fwd Avg Packets/Bulk`
65. `Fwd Avg Bulk Rate`
66. `Bwd Avg Bytes/Bulk`
67. `Bwd Avg Packets/Bulk`
68. `Bwd Avg Bulk Rate`
69. `Subflow Fwd Packets`
70. `Subflow Fwd Bytes`
71. `Subflow Bwd Packets`
72. `Subflow Bwd Bytes`
73. `Init_Win_bytes_forward`
74. `Init_Win_bytes_backward`
75. `act_data_pkt_fwd`
76. `min_seg_size_forward`
77. `Active Mean`
78. `Active Std`
79. `Active Max`
80. `Active Min`
81. `Idle Mean`
82. `Idle Std`
83. `Idle Max`
84. `Idle Min`
85. `Label`

### Identifier Columns Verification against `config.yaml`
All 5 configured identifier columns exist in the raw data once stripped of leading whitespace:
- `Flow ID` (verified present)
- `Source IP` (verified present)
- `Destination IP` (verified present)
- `Source Port` (verified present)
- `Timestamp` (verified present)

---

## Label Counts (Verified)

Total records inspected: **3,119,345** (Total labelled valid records: **2,830,743**).

| Label String (repr) | Flow Count | % of Labelled Rows | % of Raw File Rows | Attack Category |
|---|---|---|---|---|
| `'BENIGN'` | 2,273,097 | 80.30% | 72.87% | Normal Traffic |
| `'DoS Hulk'` | 231,073 | 8.16% | 7.41% | DoS Attack |
| `'PortScan'` | 158,930 | 5.61% | 5.09% | Probe / Recon |
| `'DDoS'` | 128,027 | 4.52% | 4.10% | DDoS Attack |
| `'DoS GoldenEye'` | 10,293 | 0.36% | 0.33% | DoS Attack |
| `'FTP-Patator'` | 7,938 | 0.28% | 0.25% | Brute Force |
| `'SSH-Patator'` | 5,897 | 0.21% | 0.19% | Brute Force |
| `'DoS slowloris'` | 5,796 | 0.20% | 0.19% | DoS Attack |
| `'DoS Slowhttptest'` | 5,499 | 0.19% | 0.18% | DoS Attack |
| `'Bot'` | 1,966 | 0.07% | 0.06% | Botnet Traffic |
| `'Web Attack \x96 Brute Force'` | 1,507 | 0.05% | 0.05% | Web Attack |
| `'Web Attack \x96 XSS'` | 652 | 0.02% | 0.02% | Web Attack |
| `'Infiltration'` | 36 | 0.001% | 0.001% | Infiltration |
| `'Web Attack \x96 Sql Injection'` | 21 | 0.0007% | 0.0007% | Web Attack |
| `'Heartbleed'` | 11 | 0.0004% | 0.0004% | Vulnerability Exploit |
| *Empty trailing comma rows (NaN)* | 288,602 | — | 9.25% | Corrupt artifact |

---

## Known Issues Found

1. **Non-UTF-8 Encoding (Byte `0x96`):**
   `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` contains byte `0x96` (the Windows-1252 representation of the en-dash `–`) in web attack labels (`Web Attack \x96 Brute Force`, `Web Attack \x96 XSS`, `Web Attack \x96 Sql Injection`). Attempting to read this file as strict UTF-8 raises a `UnicodeDecodeError`. Ingestion must fall back to `latin-1` or `windows-1252`.

2. **288,602 Corrupt Trailing Rows:**
   In `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`, lines 170,367 to 458,968 consist entirely of blank comma strings (`,,,,,,...`). This injects 288,602 rows of pure NaN across every column.

3. **Duplicate Column Header (`Fwd Header Length`):**
   In all 8 files, the header `Fwd Header Length` appears twice (at column position 40 and 61). Pandas renames the second occurrence to `Fwd Header Length.1`.

4. **Infinite Values (`+inf`):**
   Two rate calculation columns contain positive infinity (`+inf`):
   - `Flow Packets/s`: **2,867** `+inf` values.
   - `Flow Bytes/s`: **1,509** `+inf` values.
   This occurs when packet flows have a `Flow Duration` of 0 microseconds, causing a division by zero in the flow meter.

5. **Missing Values (`NaN`):**
   - `Flow Bytes/s` has **1,358** missing (`NaN`) values in valid flows (plus the 288,602 from the corrupt trailing rows, totaling **289,960**).

6. **Negative Value Anomalies:**
   Key network measurement columns exhibit negative values:
   - `Flow Duration`: **115** negative rows (values such as -1, -13).
   - `Flow Bytes/s`: **85** negative rows.
   These are known software bugs in CICFlowMeter caused by clock skew or 32-bit counter roll-overs.

7. **Exact Duplicate Rows:**
   There are **202** genuine duplicate flow records across the files (plus 288,601 identical empty comma lines in the Thursday morning file). These must be dropped before splitting to prevent train-test contamination.

8. **Timestamp Discrepancies:**
   - Format on Monday: `%d/%m/%Y %H:%M:%S` (includes seconds, 24-hour time).
   - Format Tuesday–Friday: `%d/%m/%Y %H:%M` (omits seconds).
   - Lack of AM/PM designation: Afternoon files record afternoon hours as 1:00 to 5:00 rather than 13:00 to 17:00, causing standard parsers to infer AM times unless adjusted.

9. **Extreme Source IP Leakage:**
   Empirical analysis reveals that almost all attacks were generated from one single static IP:
   - **`172.16.0.1`** generated **100.0%** of flows for 11 attack classes: `DDoS` (128,024 of 128,027), `DoS GoldenEye`, `DoS Hulk`, `DoS Slowhttptest`, `DoS slowloris`, `FTP-Patator`, `Heartbleed`, `PortScan`, `SSH-Patator`, `Web Attack – Brute Force`, `Web Attack – Sql Injection`, `Web Attack – XSS`.
   - **`192.168.10.8`** generated **100.0%** of `Infiltration` attacks.
   - **`205.174.165.73`** generated **35.86%** of `Bot` attacks.
   Any model trained with `Source IP` or `Destination IP` will overfit to `172.16.0.1` and achieve artificial 99.9% test accuracy while being completely non-functional on unseen real-world networks.

---

## Leakage Rules

These rules are **fixed for the entire project**. Violating any of them produces an
overoptimistic model that will fail on real traffic.

1. **Split before fitting anything.** No scaler, imputer, encoder, or resampler is
   fitted on the full dataset. All `fit()` calls happen on training data only.

2. **Remove duplicates before splitting.** Duplicate rows that span the split
   boundary would let the model "memorise" test samples during training.

3. **Drop identifier columns.** `Flow ID`, `Source IP`, `Destination IP`,
   `Source Port`, and `Timestamp` carry no causal ML signal and can artificially
   inflate accuracy by acting as row IDs. Drop them before any modelling step.

4. **Chronological split is the primary evaluation.** Because network traffic is
   time-ordered, a random split leaks future information into the training set.
   A random split is also computed and reported, but labelled as *optimistic
   comparison only* — not the official metric.

5. **Tune on validation, touch test once.** All hyperparameter choices are made
   using the validation set. The test set is opened exactly once, at the very end,
   to report final numbers. Opening it earlier invalidates the test.

6. **Resampling (over/under-sampling) on training data only.** Techniques such as
   SMOTE are applied only after the train/validation/test split, and only to the
   training fold. Applying them before the split inflates validation and test scores.

7. **Judge models by precision, recall, and F1 — not accuracy.** The dataset is
   heavily imbalanced (most flows are BENIGN). A classifier that labels everything
   as BENIGN would achieve >80 % accuracy while detecting zero attacks. Always
   report per-class precision, recall, F1, and the macro/weighted averages.

---

## Open Questions for M2 (All Resolved)

1. **Handling corrupt trailing rows:** [RESOLVED in M2] Dropped rows where `Label` is missing or all feature columns are NaN. This cleanly removes the 288,602 trailing empty comma rows in `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`.
2. **Handling duplicate `Fwd Header Length`:** [RESOLVED in M2] Verified empirically across all 8 files that `Fwd Header Length` and `Fwd Header Length.1` are 100% identical. Dropped `Fwd Header Length.1` in `standardize_flows`.
3. **Handling `\x96` in label strings:** [RESOLVED in M2] Standardized in `normalize_labels` by replacing byte `\x96`, en-dash U+2013, and replacement character U+FFFD with `-` and collapsing spaces (`Web Attack - Brute Force`, `Web Attack - XSS`, `Web Attack - Sql Injection`).
4. **Handling `+inf` and `NaN` in rate features:** [RESOLVED in M2] Coerced non-identifier columns to float32 and converted `+inf`, `-inf`, `"Infinity"`, `"-Infinity"` to `NaN`. Preserved all flows without row dropping; downstream tree models and imputers handle NaN natively.
5. **Handling negative Flow Duration:** [RESOLVED in M2] Filtered out the 115 rows with `Flow Duration < 0` in `drop_invalid_rows`.
6. **Chronological split ordering:** [RESOLVED in M2] Evaluated and adopted a per-(file, label) chronological split with a 120-second boundary purge. Monday–Thursday train / Friday test was rejected for MVP supervised learning because attack families present on Friday (`DDoS`, `PortScan`, `Bot`) do not appear earlier in the week.

---

## Cleaning Rules (M2)

Data cleaning in M2 is strictly leakage-free and does not fit any parameters on the data:

1. **Rule 1: Drop empty corrupt trailing rows**
   - *Why:* `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` contains 288,602 trailing lines consisting of pure empty commas with no data.
   - *Rows affected:* 288,602 rows dropped.
2. **Rule 2: Drop negative flow durations**
   - *Why:* `Flow Duration < 0` is physically impossible and represents a known 32-bit counter roll-over bug in CICFlowMeter. Zero-duration flows are kept valid.
   - *Rows affected:* 115 rows dropped.
3. **Rule 3: Label normalization**
   - *Why:* Non-UTF-8 bytes (`\x96`) and spacing inconsistencies in attack names cause categorical mismatch across platforms.
   - *Rows affected:* 2,179 attack rows normalized; 0 rows dropped.
4. **Rule 4: Drop duplicate feature header**
   - *Why:* `Fwd Header Length` appeared twice in all 8 raw CSVs. The duplicate column `Fwd Header Length.1` was proven 100% identical and was dropped.
   - *Columns affected:* 1 column dropped (from 85 columns down to 84).
5. **Rule 5: Coerce features to float32 and convert infinite values to NaN**
   - *Why:* Rate columns (`Flow Packets/s`, `Flow Bytes/s`) contain `+inf` when `Flow Duration == 0`. Converting infinities to `np.nan` allows tree models and pipelines to handle them cleanly without loss of network flow rows.
   - *Rows affected:* 0 rows dropped.
6. **Rule 6: Constant column pruning (Fitted on Train rows only)**
   - *Why:* Features with zero variance carry zero predictive signal and waste memory. Crucially, constant columns were identified **strictly from the 1,724,646 training rows** to prevent data leakage.
   - *Columns pruned:* 8 columns (`Bwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bulk Rate`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`). All 8 had constant value `0.0`.
   - *Final feature column count:* 70 numeric features.

---

## Timestamp Correction (Verified)

Analysis of raw timestamps confirmed that raw timestamps lacked AM/PM markers, causing afternoon hours (1:00 PM to 5:00 PM) to appear as hours 1 to 5.

### Verified Raw Hour Distribution
Across all 3,119,345 raw rows in all 8 files, the raw parsed hours fell strictly into two disjoint sets:
- **Morning hours:** {8, 9, 10, 11, 12}
- **Afternoon hours:** {1, 2, 3, 4, 5}
- **Hours 0, 6, 7, and >= 13:** Exactly **0** rows across the entire dataset.

### Correction Applied & Verification Results
With `pm_hour_threshold = 8`, any timestamp with `hour < 8` was shifted by `+12 hours`:
- **Calendar Date Consistency:** 100% of flows in each file fall on exactly one calendar date (Monday July 3, Tuesday July 4, Wednesday July 5, Thursday July 6, Friday July 7).
- **Time Span:** Plausible business working hours spanning approx 08:42:00 to 17:10:00.
- **Out-of-order fraction:** < 0.8% across all files (flows are captured roughly in chronological order, with minor packet-reassembly jitter).

---

## Split Design

### Strategy: Per-(Source File, Label) Chronological Split with Boundary Purging
Network flows are temporally ordered. A random split allows temporal autocorrelation leakage where flows from the same burst appear in both train and test sets.
- **Train fraction:** 70%
- **Validation fraction:** 15%
- **Test fraction:** 15%
- **Purge buffer:** 120 seconds around both cut boundaries (`[t_cut - 120s, t_cut + 120s]`). Boundary flows in the purge window are excluded from all splits to prevent cross-split time leakage.
- **Purge safety cap:** If purging exceeds 25% of a group's rows or leaves a split partition empty, a plain chronological index cut is used as a fallback to guarantee non-empty partitions.

### Why not Monday–Thursday Train / Friday Test?
The dataset designers generated specific attacks on specific days:
- Friday contains all `DDoS`, `PortScan`, and `Bot` attacks.
- Monday–Thursday contains zero `DDoS`, zero `PortScan`, and zero `Bot` attacks.
Training on Mon–Thu and testing on Friday would mean evaluating a supervised classifier on classes it was never trained on. That tests **zero-shot unseen attack generalization** (which is scheduled for Phase 12). For standard supervised intrusion detection (MVP), per-(file, label) chronological splitting ensures all attack classes are represented in train, validation, and test splits without leakage.

---

## Duplicates and Label Conflicts

### Exact Deduplication
Exact duplicate rows (identical feature vector and label) were deduplicated prior to splitting, retaining the earliest flow by timestamp and file order:
- **Raw cleaned rows:** 2,830,628
- **Exact duplicate rows removed:** **331,194** (11.70%)
- **Unique clean rows retained:** **2,499,434**

#### Per-Label Duplicates Breakdown
| Label | Duplicates Removed | % of Label Rows |
|---|---|---|
| `BENIGN` | 199,411 | 8.77% |
| `PortScan` | 68,111 | 42.85% |
| `DoS Hulk` | 58,224 | 25.19% |
| `SSH-Patator` | 2,678 | 45.41% |
| `FTP-Patator` | 2,005 | 25.26% |
| `DoS slowloris` | 422 | 7.28% |
| `DoS Slowhttptest` | 271 | 4.93% |
| `Web Attack - Brute Force` | 37 | 2.46% |
| `Bot` | 13 | 0.66% |
| `DDoS` | 11 | 0.009% |
| `DoS GoldenEye` | 11 | 0.11% |

### Label Conflicts
A label conflict occurs when two network flows have identical numerical feature vectors but different labels (e.g., identical TCP teardown packets labeled as BENIGN in one session and attack in another):
- **Distinct conflicting feature vectors:** **719**
- **Total rows involved:** **7,144** rows
- **Handling:** Following the specification, conflicting rows were **kept as separate records** because their ground-truth labels differ.

---

## Final Class Counts per Split

### Primary: Chronological Split (with 120s Boundary Purge)
Total clean rows: **2,499,434** (Train: 1,724,646 | Val: 341,165 | Test: 358,598 | Purged: 75,025).

| Label | Purged | Test | Train | Val | Total |
|---|---|---|---|---|---|
| `BENIGN` | 73,376 | 295,041 | 1,427,098 | 278,056 | 2,073,571 |
| `Bot` | 218 | 280 | 1,194 | 261 | 1,953 |
| `DDoS` | 0 | 19,203 | 89,611 | 19,202 | 128,016 |
| `DoS GoldenEye` | 0 | 1,543 | 7,197 | 1,542 | 10,282 |
| `DoS Hulk` | 0 | 25,928 | 120,994 | 25,927 | 172,849 |
| `DoS Slowhttptest` | 0 | 785 | 3,659 | 784 | 5,228 |
| `DoS slowloris` | 0 | 807 | 3,761 | 806 | 5,374 |
| `FTP-Patator` | 932 | 702 | 3,908 | 391 | 5,933 |
| `Heartbleed` | 0 | 2 | 7 | 2 | 11 |
| `Infiltration` | 0 | 6 | 25 | 5 | 36 |
| `PortScan` | 0 | 13,623 | 63,573 | 13,623 | 90,819 |
| `SSH-Patator` | 499 | 355 | 2,120 | 245 | 3,219 |
| `Web Attack - Brute Force` | 0 | 221 | 1,029 | 220 | 1,470 |
| `Web Attack - Sql Injection` | 0 | 4 | 14 | 3 | 21 |
| `Web Attack - XSS` | 0 | 98 | 456 | 98 | 652 |
| **Total** | **75,025** | **358,598** | **1,724,646** | **341,165** | **2,499,434** |

### Comparison: Stratified Random Split (Optimistic Baseline)
Total clean rows: **2,499,434** (Train: 1,749,598 | Val: 374,914 | Test: 374,922 | Purged: 0).

| Label | Test | Train | Val | Total |
|---|---|---|---|---|
| `BENIGN` | 311,036 | 1,451,499 | 311,036 | 2,073,571 |
| `Bot` | 293 | 1,367 | 293 | 1,953 |
| `DDoS` | 19,203 | 89,611 | 19,202 | 128,016 |
| `DoS GoldenEye` | 1,543 | 7,197 | 1,542 | 10,282 |
| `DoS Hulk` | 25,928 | 120,994 | 25,927 | 172,849 |
| `DoS Slowhttptest` | 785 | 3,659 | 784 | 5,228 |
| `DoS slowloris` | 807 | 3,761 | 806 | 5,374 |
| `FTP-Patator` | 890 | 4,153 | 890 | 5,933 |
| `Heartbleed` | 2 | 7 | 2 | 11 |
| `Infiltration` | 6 | 25 | 5 | 36 |
| `PortScan` | 13,623 | 63,573 | 13,623 | 90,819 |
| `SSH-Patator` | 483 | 2,253 | 483 | 3,219 |
| `Web Attack - Brute Force` | 221 | 1,029 | 220 | 1,470 |
| `Web Attack - Sql Injection` | 4 | 14 | 3 | 21 |
| `Web Attack - XSS` | 98 | 456 | 98 | 652 |
| **Total** | **374,922** | **1,749,598** | **374,914** | **2,499,434** |

### Fallback Groups (Plain Index Cut)
11 groups fell back to plain index cuts without time purging:
1. `(Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv, DDoS)`: size=128,016 | purging 39.8% exceeds max 25.0%
2. `(Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv, PortScan)`: size=90,819 | purging 51.9% exceeds max 25.0%
3. `(Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv, Infiltration)`: size=36 | size < 500
4. `(Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv, Web Attack - Brute Force)`: size=1,470 | purging 25.6% exceeds max 25.0%
5. `(Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv, Web Attack - XSS)`: size=652 | purging 40.3% exceeds max 25.0%
6. `(Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv, Web Attack - Sql Injection)`: size=21 | size < 500
7. `(Wednesday-workingHours.pcap_ISCX.csv, DoS slowloris)`: size=5,374 | purging 37.6% exceeds max 25.0%
8. `(Wednesday-workingHours.pcap_ISCX.csv, DoS Slowhttptest)`: size=5,228 | purging 50.6% exceeds max 25.0%
9. `(Wednesday-workingHours.pcap_ISCX.csv, DoS Hulk)`: size=172,849 | purging 41.7% exceeds max 25.0%
10. `(Wednesday-workingHours.pcap_ISCX.csv, DoS GoldenEye)`: size=10,282 | purging 40.1% exceeds max 25.0%
11. `(Wednesday-workingHours.pcap_ISCX.csv, Heartbleed)`: size=11 | size < 500

---

## Known Limitations

1. **Session & Tool Overfitting:** Attack traffic was generated using specific attack tools from specific IP addresses. Even within a chronological split, the same attack tool configuration appears across train and test partitions. Real-world accuracy against novel tool variants will be lower than lab test scores.
2. **Extreme Class Imbalance:** Classes such as `Heartbleed` (11 flows total), `Web Attack - Sql Injection` (21 flows total), and `Infiltration` (36 flows total) have too few instances for statistically stable F1-scores.
3. **Destination Port Memorization:** `Destination Port` is currently retained as a feature. In M3, feature importance and ablation tests must evaluate whether the Random Forest relies heavily on destination port (e.g., port 80 for Web Attacks, port 21 for FTP-Patator, port 22 for SSH-Patator).
4. **Negative Values in Window Size Columns:** `Init_Win_bytes_forward` and `Init_Win_bytes_backward` contain values of `-1` (indicating that the TCP window size was unadvertised or flow was not an initial SYN handshake). These are valid semantic indicators in TCP analysis and are retained as-is.

