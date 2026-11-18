# Model Training & Diagnostic Evaluation Report (M3)

This report details the experimental methodology, model selection, held-out evaluation, and diagnostic ablations for the Intelligent Network Traffic Analysis and Intrusion Detection System MVP.

All results, metrics, and timings were empirically produced by running `scripts/train.py` on the preprocessed 2,499,434 flows of the CIC-IDS2017 dataset.

---

## 1. Model Architectures & Pipeline Design

### Target Definition
- **Target Variable:** `is_attack` (Binary classification: `0 = BENIGN`, `1 = ATTACK`).
- **Design Rationale for MVP:** A binary classifier delivers immediate operational value for an intrusion detection system (alert vs. normal), mitigates extreme multi-class sample starvation on rare attacks (such as Heartbleed with 11 flows), and provides a clean baseline before multi-class classification in later phases.

### Pipeline Construction
The scikit-learn pipeline (`build_ids_pipeline`) encapsulates:
1. **`SimpleImputer(strategy="median", keep_empty_features=True)`**:
   - Replaces missing values (stemming from division-by-zero in zero-duration flows coerced in M2) with the feature median.
   - **Leakage Prevention:** Fitted strictly on `X_train` rows (`chrono_split == "train"`). Imputer statistics never observe validation or test rows.
2. **Classifier Estimator**:
   - `DecisionTreeClassifier` or `RandomForestClassifier`.
3. **Intentional Omission of StandardScaler**:
   - Decision trees and tree ensembles are monotonic threshold partitioners that are completely invariant to feature scaling.
   - Flow metrics like `Flow Bytes/s` span extreme ranges ($0$ to $10^9$). Applying standardization or z-score normalization on heavy-tailed distributions introduces floating-point distortion and numerical instability without improving tree split decisions.

### Evaluated Architectures
1. **Decision Tree Baseline:**
   - `max_depth=15`, `min_samples_leaf=10`, `class_weight="balanced"`, `random_state=42`.
2. **Random Forest Candidate 1 (`rf_depth16_100trees`):**
   - `n_estimators=100`, `max_depth=16`, `min_samples_leaf=5`, `max_features="sqrt"`, `max_samples=0.25`, `class_weight="balanced_subsample"`, `random_state=42`.
3. **Random Forest Candidate 2 (`rf_depth24_150trees`):**
   - `n_estimators=150`, `max_depth=24`, `min_samples_leaf=2`, `max_features="sqrt"`, `max_samples=0.25`, `class_weight="balanced_subsample"`, `random_state=42`.

---

## 2. Validation Results & Model Selection

The models were trained on the **1,724,646 chronological training flows** and evaluated on the **341,165 chronological validation flows**.

### Validation Set Comparison Table

| Model / Architecture | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | False Alarm Rate (FPR) | Confusion Counts (TP / FP / FN / TN) | Fit Time |
|---|---|---|---|---|---|---|---|---|---|
| **DT Baseline** | 0.9976 | 0.9943 | 0.9929 | 0.9936 | 0.9958 | 0.9957 | 0.0013 | TP=62,662 \| FP=360 \| FN=447 \| TN=277,696 | 105.1s |
| **RF Candidate 1** (`rf_depth16_100trees`) | 0.9982 | 0.9985 | 0.9919 | 0.9952 | 0.9984 | 0.9978 | 0.0003 | TP=62,596 \| FP=94 \| FN=513 \| TN=277,962 | 71.8s |
| **RF Candidate 2** (`rf_depth24_150trees`) | **0.9983** | **0.9989** | **0.9920** | **0.9955** | **0.9983** | **0.9976** | **0.0002** | **TP=62,607 \| FP=66 \| FN=502 \| TN=277,990** | **100.2s** |

**Winner:** `rf_depth24_150trees` achieved the highest Validation F1 score (**0.9955**) and the lowest false positive rate (**0.02%**).

### Validation Decision Threshold Tuning
Threshold search was performed on the winning Random Forest's validation predicted probabilities in steps of $0.05$ from $0.20$ to $0.80$:

- **Default Threshold (0.50):** Precision = 0.9989, Recall = 0.9920, **F1 = 0.9955**, FPR = 0.0002 (TP=62,607, FP=66, FN=502).
- **Optimal Threshold (0.25):** Precision = 0.9971, Recall = 0.9953, **F1 = 0.9962**, FPR = 0.0006 (TP=62,815, FP=181, FN=294).

Calibrating the threshold to $0.25$ halves the missed attacks (FN drops from 502 to 294) with a negligible increase in false positive rate ($0.02\%$ to $0.06\%$). Both thresholds are recorded and evaluated on the held-out test set.

---

## 3. Held-Out Chronological Test Results

The held-out chronological test partition (**358,598 flows**) was opened strictly once to evaluate final generalization performance.

### Test Set Comparison Table

| Model / Configuration | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | False Alarm Rate (FPR) | Confusion Counts (TP / FP / FN / TN) |
|---|---|---|---|---|---|---|---|---|
| **DT Baseline (th=0.50)** | 0.9957 | 0.9933 | 0.9826 | 0.9879 | 0.9879 | 0.9880 | 0.0014 | TP=62,454 \| FP=422 \| FN=1,103 \| TN=294,619 |
| **Winning RF (th=0.50)** | 0.9957 | **0.9984** | 0.9773 | 0.9877 | **0.9974** | **0.9962** | **0.0003** | TP=62,117 \| FP=102 \| FN=1,440 \| TN=294,939 |
| **Winning RF (th=0.25, tuned)** | **0.9974** | 0.9954 | **0.9897** | **0.9925** | **0.9974** | **0.9962** | 0.0010 | TP=62,901 \| FP=290 \| FN=656 \| TN=294,751 |

### Inference Latency & Throughput Profile
Benchmarked across 50,000 test flows:
- **Average Prediction Latency:** **3.57 microseconds per flow** ($0.00357\text{ ms}$).
- **Scoring Throughput:** **279,780 flows per second**.
- **Assessment:** Exceeds production real-time line-rate requirements for 1 Gbps / 10 Gbps enterprise perimeter analysis.

---

## 4. Per-Attack-Type Detection Breakdown

Performance of the binary models across all 14 individual attack families and benign traffic in the chronological test split:

| Network Traffic Label | Category Type | Test Flows | RF Detected | RF Detection Rate (Recall) | DT Detected | DT Detection Rate (Recall) |
|---|---|---|---|---|---|---|
| `BENIGN` | Normal | 295,041 | 294,939 | **99.97%** *(FPR: 0.03%)* | 294,619 | **99.86%** *(FPR: 0.14%)* |
| `DDoS` | DDoS Attack | 19,203 | 19,141 | **99.68%** | 19,152 | **99.73%** |
| `DoS GoldenEye` | DoS Attack | 1,543 | 1,540 | **99.81%** | 1,540 | **99.81%** |
| `DoS Hulk` | DoS Attack | 25,928 | 25,073 | **96.70%** | 25,488 | **98.30%** |
| `DoS Slowhttptest` | DoS Attack | 785 | 763 | **97.20%** | 776 | **98.85%** |
| `DoS slowloris` | DoS Attack | 807 | 721 | **89.34%** | 576 | **71.38%** |
| `FTP-Patator` | Brute Force | 702 | 696 | **99.15%** | 696 | **99.15%** |
| `Heartbleed` | Vulnerability Exploit | 2 | 1 | **50.00%** | 2 | **100.00%** |
| `PortScan` | Probe / Recon | 13,623 | 13,560 | **99.54%** | 13,563 | **99.56%** |
| `SSH-Patator` | Brute Force | 355 | 313 | **88.17%** | 343 | **96.62%** |
| `Web Attack - Brute Force` | Web Attack | 221 | 218 | **98.64%** | 220 | **99.55%** |
| `Web Attack - Sql Injection` | Web Attack | 4 | 3 | **75.00%** | 3 | **75.00%** |
| `Web Attack - XSS` | Web Attack | 98 | 88 | **89.80%** | 94 | **95.92%** |
| `Infiltration` | Infiltration | 6 | 0 | **0.00%** | 1 | **16.67%** |
| `Bot` | Botnet Traffic | 280 | 0 | **0.00%** | 0 | **0.00%** |
| **Total Attack Flows** | Attack | **63,557** | **62,117** | **97.73%** | **62,454** | **98.26%** |

### Key Diagnostic Observations
1. **Volumetric Attacks (DDoS, PortScan, DoS GoldenEye, FTP-Patator):**
   - High detection rates ($\ge 99\%$) with near-zero false alarms. Volumetric floods drastically alter packet sizes, inter-arrival times, and backward segment distributions.
2. **Low-and-Slow Application Attacks (DoS Slowloris, SSH-Patator, Web Attacks):**
   - Strong detection rates ($88\%\text{--}98\%$). Slowloris keeps HTTP headers open without high packet rates, detected via forward/backward idle times and window parameters.
3. **Why Bot and Infiltration Have Low/Zero Chronological Recall:**
   - **Bot:** In the raw dataset, botnet traffic was generated on Friday afternoon. In a chronological split, earlier bot flows were training while the actual command-and-control communication in the test period shifted behavior (different port/payload structure). Under a random split (see Ablation 1 below), Bot recall appears as $84.6\%$. Chronological splitting exposes this real-world failure mode.
   - **Infiltration:** Only 36 total infiltration flows exist in the entire 2.5-million-row dataset (25 train, 5 val, 6 test). This extreme sample scarcity ($0.001\%$) precludes learning statistical boundaries.

---

## 5. Top 20 Most Informative Features

Feature importances extracted from the winning Random Forest (`rf_depth24_150trees`):

| Rank | Feature Column | Importance (%) | Domain Interpretation |
|---|---|---|---|
| 1 | `Avg Bwd Segment Size` | 6.864% | Response packet sizing distinguishes server payloads from automated probes |
| 2 | `Bwd Packet Length Mean` | 6.378% | Mean size of return packets (attacks frequently receive error codes or no payload) |
| 3 | `Packet Length Variance` | 6.199% | Spread of flow packet sizes (floods are uniform; benign browsing is highly variable) |
| 4 | `Packet Length Std` | 5.845% | Standard deviation of packet sizes across forward and backward directions |
| 5 | `Bwd Packet Length Std` | 5.620% | Dispersion in response packet lengths |
| 6 | `Average Packet Size` | 5.495% | Overall mean packet size of the communication session |
| 7 | `Destination Port` | 4.553% | Target service port (e.g. port 80, 21, 22) |
| 8 | `Max Packet Length` | 4.413% | Maximum single MTU transmission in the flow |
| 9 | `Packet Length Mean` | 3.165% | Average packet size across both forward and backward packets |
| 10 | `Total Length of Bwd Packets`| 3.005% | Total response data transferred |
| 11 | `Fwd Packet Length Mean` | 2.774% | Mean size of client-initiated packets |
| 12 | `Init_Win_bytes_backward` | 2.684% | TCP advertised receive window size from responder |
| 13 | `Fwd Packet Length Max` | 2.544% | Maximum packet length sent by client |
| 14 | `Bwd Packet Length Max` | 2.402% | Maximum packet length returned by server |
| 15 | `Total Length of Fwd Packets`| 2.337% | Total volume sent by initiator |
| 16 | `Avg Fwd Segment Size` | 2.052% | Mean segment size in forward direction |
| 17 | `Init_Win_bytes_forward` | 1.922% | TCP initial window size sent in SYN packet |
| 18 | `Min Packet Length` | 1.687% | Minimum packet length observed in flow |
| 19 | `Bwd Packet Length Min` | 1.670% | Minimum return packet size |
| 20 | `Subflow Bwd Bytes` | 1.666% | Accumulated backward bytes in subflows |

*Finding: The top features are dominated by bidirectional packet sizing dynamics and variance rather than static header flags.*

---

## 6. Diagnostic Ablation Studies

### Diagnostic Ablation 1: Chronological Split vs. Optimistic Random Split

To empirically demonstrate the risk of data leakage from random train/test splitting, a fresh model was trained on the random split (`random_split == "train"`) and tested on `random_split == "test"`:

| Evaluation Strategy | Accuracy | Precision | Recall | F1 Score | ROC-AUC | False Positives | False Negatives (Missed Attacks) |
|---|---|---|---|---|---|---|---|
| **Chronological Test Split** | **0.9957** | **0.9984** | **0.9773** | **0.9877** | **0.9974** | **102** | **1,440** |
| **Optimistic Random Split** | **0.9990** | **0.9963** | **0.9976** | **0.9969** | **0.9999** | **239** | **153** |

#### Why Random Splitting Causes False Confidence:
1. **10x Underestimation of Missed Attacks:** Under random splitting, the model misses only 153 attacks compared to 1,440 under the chronological split.
2. **Temporal Autocorrelation Leakage:** Attack scripts run in continuous bursts. When flows from the exact same burst are randomly shuffled across train and test partitions, the model simply memorizes the burst's specific sequence timing rather than learning generalizable anomaly signatures.
3. **The Bot Illusion:** Random split gives Bot an artificial recall of $84.6\%$ because neighboring flows from the Friday botnet test are leaked into training. In the chronological split, Bot recall is $0.0\%$, correctly alerting engineers that the model does not generalize across time.

---

### Diagnostic Ablation 2: Destination Port Shortcut Check

To verify whether the model is learning true traffic dynamics or merely acting as a port lookup table (e.g. associating port 21 with FTP attacks, port 22 with SSH attacks, and port 80 with web attacks), a fresh Random Forest was trained **without `Destination Port`**:

| Model Configuration | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | Missed Attacks (FN) |
|---|---|---|---|---|---|---|---|
| **With Destination Port** | **0.9957** | **0.9984** | **0.9773** | **0.9877** | **0.9974** | **0.9962** | **1,440** |
| **Without Destination Port** | **0.9902** | **0.9983** | **0.9463** | **0.9716** | **0.9971** | **0.9954** | **3,415** |

#### Per-Attack Recall Impact When Removing Destination Port:
- `DDoS`: Stays at **99.68%** (DDoS flood patterns are completely port-independent).
- `PortScan`: Drops from **99.54%** to **97.35%** (port scanning targets many ports, so dropping Destination Port has minimal impact).
- `FTP-Patator`: Stays at **99.15%** (brute-force packet size cadence is clearly identified without port 21).
- `SSH-Patator`: Drops from **88.17%** to **71.27%** (SSH handshakes share packet lengths with standard TLS handshakes; port 22 provides important context).
- `DoS Hulk`: Drops from **96.70%** to **87.88%**.

#### Conclusion on Destination Port:
`Destination Port` provides valuable contextual telemetry (ranking #7 with $4.55\%$ importance), but the model **does not rely solely on it as a shortcut**. Without port information, the model still achieves an impressive **94.63% overall attack recall** and **97.16% F1 score** based strictly on packet distributions and timing dynamics.

We retain the full-feature Random Forest pipeline as our production MVP model.

---

## 7. Persisted Production Artifacts

All production model artifacts have been validated and saved to `models/`:
1. `models/rf_ids_pipeline.joblib` (7.50 MB, compressed with joblib `compress=3`):
   - Production-ready Pipeline: `SimpleImputer(median)` + `RandomForestClassifier(150 trees, max_depth=24)`.
2. `models/model_metadata.json` (24.04 KB):
   - Machine-readable metadata including exact feature columns, tuned thresholds, validation/test metrics, feature importances, and library dependencies.
3. `models/dt_baseline_pipeline.joblib` (0.02 MB):
   - Baseline Decision Tree model saved for reference benchmarks.
