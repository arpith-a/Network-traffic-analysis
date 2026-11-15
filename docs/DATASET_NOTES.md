# Dataset Notes — CIC-IDS2017

> All sections marked **"To be filled in M1"** will be completed during Milestone 1
> (download, inspect, and document the dataset).

---

## Source

_To be filled in M1._

Expected: University of New Brunswick, Canadian Institute for Cybersecurity (CIC).
URL: <https://www.unb.ca/cic/datasets/ids-2017.html>

---

## Files Used

_To be filled in M1._

The dataset is split across multiple daily CSV files (Monday–Friday).
List which files are used, their sizes, and their date ranges here.

---

## Columns (Verified)

_To be filled in M1._

Paste the exact column names as they appear in the CSV headers.
Flag any columns whose names differ from those in `config.yaml` → `data.identifier_columns`.

---

## Label Counts (Verified)

_To be filled in M1._

| Label | Count | % of total |
|-------|-------|-----------|
| BENIGN | — | — |
| (attack types) | — | — |

---

## Known Issues Found

_To be filled in M1._

Document problems discovered during inspection, for example:
- Infinite values in specific columns
- NaN counts per column
- Duplicate rows
- Columns with near-zero variance
- Encoding inconsistencies in the Label column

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
