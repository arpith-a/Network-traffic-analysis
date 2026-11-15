# Intelligent Network Traffic Analysis and Intrusion Detection System

A beginner-friendly, fully open-source project that trains a **Random Forest** classifier
on the [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) dataset and surfaces
the results through an interactive **Streamlit** dashboard.

---

## What the MVP Does

1. You upload a CSV of network flows (CIC-IDS2017 format) through the web UI.
2. The system cleans the data and passes each flow through a pre-trained Random Forest model.
3. A Streamlit dashboard shows traffic statistics and detected attacks — computed entirely
   from the uploaded data and real model output. **Nothing is hardcoded.**

All tools used are free and open-source. No paid APIs or cloud services are required.

---

## Prerequisites

| Requirement | Minimum version | Notes |
|-------------|----------------|-------|
| Python | 3.10 | 3.11+ recommended |
| Git | any recent | For version control |

---

## Setup Instructions

### Windows

```powershell
# 1. Clone or download the repository
cd "C:\path\to\your\projects"
git clone <repo-url>
cd network-traffic-analyzer

# 2. Create the virtual environment
python -m venv .venv

# 3. Activate the virtual environment
.venv\Scripts\activate

# 4. Upgrade pip
python -m pip install --upgrade pip

# 5. Install all dependencies
pip install -r requirements-dev.txt

# 6. Install the nta package in editable mode
pip install -e .

# 7. Verify your environment
python scripts/check_env.py
```

### Linux / macOS

```bash
# 1. Clone or download the repository
cd ~/projects
git clone <repo-url>
cd network-traffic-analyzer

# 2. Create the virtual environment
python3 -m venv .venv

# 3. Activate the virtual environment
source .venv/bin/activate

# 4. Upgrade pip
pip install --upgrade pip

# 5. Install all dependencies
pip install -r requirements-dev.txt

# 6. Install the nta package in editable mode
pip install -e .

# 7. Verify your environment
python scripts/check_env.py
```

---

## Folder Structure

```
network-traffic-analyzer/
├── config/
│   └── config.yaml          # All project settings in one place
├── data/
│   ├── raw/                 # CIC-IDS2017 CSV files (not committed to git)
│   ├── processed/           # Cleaned and split datasets
│   └── samples/             # Small samples for quick tests
├── docs/
│   ├── ROADMAP.md           # MVP milestones + full 14-phase roadmap
│   └── DATASET_NOTES.md     # Dataset facts, known issues, leakage rules
├── logs/                    # Rotating application log files
├── models/                  # Trained model binaries (.joblib)
├── scripts/
│   └── check_env.py         # Environment sanity-checker
├── src/
│   └── nta/                 # The installable Python package
│       ├── __init__.py
│       ├── config.py        # Config loader and path helper
│       └── logger.py        # Centralised logging setup
├── tests/
│   └── test_smoke.py        # Smoke tests (run with: pytest -v)
├── .gitignore
├── pyproject.toml           # Package metadata and build config
├── requirements.txt         # Runtime dependencies
└── requirements-dev.txt     # Runtime + dev/test dependencies
```

---

## Running the Tests

```bash
pytest -v
```

---

## Ethical Use

> **Important:** This tool is intended for educational and research purposes only.
> Only analyse network traffic data that you own or have explicit written permission
> to analyse. Capturing or inspecting traffic on networks without authorisation may
> be illegal in your jurisdiction. The authors accept no liability for misuse.
