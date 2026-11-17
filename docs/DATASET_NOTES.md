# Dataset Notes — CIC-IDS2017

This document records the verified empirical findings from inspecting the raw CIC-IDS2017
dataset in milestone M1 via `scripts/inspect_dataset.py`.

---

## Source

* **Dataset:** CIC-IDS2017 (Canadian Institute for Cybersecurity, University of New Brunswick)
* **Variant:** **TrafficLabelling / GeneratedLabelledFlows** (contains raw flow metadata including Flow ID, Source IP, Destination IP, Source Port, Destination Port, Protocol, and Timestamp).
* **Reference URL:** <https://www.unb.ca/cic/datasets/ids-2017.html>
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

## Open Questions for M2

1. **Handling corrupt trailing rows:** How to cleanly discard the 288,602 empty comma rows from `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`? *(Dropping rows where `Label` or all feature columns are NaN is the clean solution).*
2. **Handling duplicate `Fwd Header Length`:** Drop `Fwd Header Length.1` (the second identical column) during column selection.
3. **Handling `\x96` in label strings:** Standardize Web Attack label strings by replacing `\x96` with ASCII hyphens (`-`) or clean names: `Web Attack - Brute Force`, `Web Attack - XSS`, `Web Attack - Sql Injection`.
4. **Handling `+inf` and `NaN` in rate features:** How to treat the 2,867 `+inf` values in `Flow Packets/s` and 1,509 `+inf` / 1,358 `NaN` in `Flow Bytes/s`? *(Options: drop the flows with Flow Duration <= 0, or cap at max valid float/impute).*
5. **Handling negative Flow Duration:** Filter out the 115 rows with negative duration values as invalid artifacts.
6. **Chronological split ordering:** Monday through Thursday files represent chronological progression (July 3 to July 6); Friday (July 7) can serve as an ideal held-out test day.
