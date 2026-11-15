"""
scripts/check_env.py
--------------------
Environment sanity-checker for the Network Traffic Analyzer project.

What it does:
  Runs a series of checks against your Python environment and prints a
  clearly labelled result — PASS, WARN, or FAIL — for each one.
  At the end it prints a summary and exits with a non-zero status code
  only if at least one check FAILed (so CI pipelines can catch problems).

Why it matters:
  Setting up a data-science project requires the right Python version,
  all dependencies installed, enough disk space for large datasets, and
  enough RAM to process them. Running this script once after setup
  confirms everything is ready before you waste time downloading gigabytes
  of data only to hit an import error.

Usage:
  python scripts/check_env.py
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# ANSI colour helpers (Windows 10+ supports ANSI; we fall back gracefully)
# ---------------------------------------------------------------------------
# Using short codes so the output is readable even without colour support.
_GREEN  = "\033[32m"
_YELLOW = "\033[33m"
_RED    = "\033[31m"
_RESET  = "\033[0m"

PASS = f"{_GREEN}PASS{_RESET}"
WARN = f"{_YELLOW}WARN{_RESET}"
FAIL = f"{_RED}FAIL{_RESET}"

# Track results so we can print a final summary.
results: list[tuple[str, str]] = []   # (label, status)
has_fail = False


def report(label: str, status: str, detail: str = "") -> None:
    """Print one result line and record it."""
    global has_fail
    suffix = f"  — {detail}" if detail else ""
    print(f"  [{status}] {label}{suffix}")
    results.append((label, status))
    if "FAIL" in status:
        has_fail = True


# ---------------------------------------------------------------------------
# Add the project src/ directory to sys.path so we can import 'nta' even if
# the user has not yet run 'pip install -e .' (graceful fallback).
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent          # scripts/
_PROJECT_ROOT = _SCRIPT_DIR.parent                     # network-traffic-analyzer/
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


# ===========================================================================
# CHECK 1 — Python version
# ===========================================================================
print("\n" + "=" * 60)
print("  Network Traffic Analyzer — Environment Check")
print("=" * 60 + "\n")

print("[ Python version ]")
try:
    major, minor = sys.version_info.major, sys.version_info.minor
    version_str = f"{major}.{minor}.{sys.version_info.micro}"
    if (major, minor) >= (3, 10):
        report("Python >= 3.10", PASS, version_str)
    else:
        report(
            "Python >= 3.10",
            FAIL,
            f"Found {version_str}. Please install Python 3.10 or later and "
            "recreate the virtual environment.",
        )
except Exception as exc:
    report("Python version check", FAIL, str(exc))


# ===========================================================================
# CHECK 2 — Required package imports
# ===========================================================================
print("\n[ Required packages ]")

# Map of import name -> display name for version attribute lookup
PACKAGES: list[tuple[str, str]] = [
    ("pandas",      "pandas"),
    ("numpy",       "numpy"),
    ("sklearn",     "scikit-learn"),
    ("joblib",      "joblib"),
    ("matplotlib",  "matplotlib"),
    ("streamlit",   "streamlit"),
    ("yaml",        "pyyaml"),
    ("psutil",      "psutil"),
]

for import_name, display_name in PACKAGES:
    try:
        mod = importlib.import_module(import_name)
        # Try the most common version attributes in order.
        version = (
            getattr(mod, "__version__", None)
            or getattr(mod, "version", None)
            or getattr(mod, "VERSION", None)
            or "version unknown"
        )
        report(display_name, PASS, str(version))
    except ImportError as exc:
        report(
            display_name,
            FAIL,
            f"Cannot import '{import_name}'. Run: pip install -r requirements-dev.txt",
        )
    except Exception as exc:
        report(display_name, FAIL, str(exc))


# ===========================================================================
# CHECK 3 — Config loads and all directories exist / are creatable
# ===========================================================================
print("\n[ Configuration and project directories ]")
try:
    from nta.config import get_config, get_path  # type: ignore[import]

    cfg = get_config()
    report("config.yaml loads", PASS)

    paths_section: dict = cfg.get("paths", {})
    if not paths_section:
        report("paths section in config", FAIL, "No keys found under 'paths'")
    else:
        for key in paths_section:
            try:
                p = get_path(key)
                report(f"  paths.{key}", PASS, str(p))
            except Exception as exc:
                report(f"  paths.{key}", FAIL, str(exc))
except FileNotFoundError as exc:
    report("config.yaml loads", FAIL, str(exc))
except Exception as exc:
    report("config.yaml loads", FAIL, str(exc))


# ===========================================================================
# CHECK 4 — Disk space (>= 10 GB recommended for the CIC-IDS2017 dataset)
# ===========================================================================
print("\n[ System resources ]")
try:
    usage = shutil.disk_usage(_PROJECT_ROOT)
    free_gb = usage.free / (1024 ** 3)
    detail = f"{free_gb:.1f} GB free on the project drive"
    if free_gb >= 10:
        report("Disk space >= 10 GB", PASS, detail)
    else:
        report(
            "Disk space >= 10 GB",
            WARN,
            f"{detail}. The CIC-IDS2017 dataset is ~6–8 GB. "
            "Free up space before downloading in M1.",
        )
except Exception as exc:
    report("Disk space check", WARN, str(exc))


# ===========================================================================
# CHECK 5 — RAM (>= 8 GB recommended)
# ===========================================================================
try:
    import psutil  # already checked above; safe to import here

    total_gb = psutil.virtual_memory().total / (1024 ** 3)
    detail = f"{total_gb:.1f} GB total RAM"
    if total_gb >= 8:
        report("RAM >= 8 GB", PASS, detail)
    else:
        report(
            "RAM >= 8 GB",
            WARN,
            f"{detail}. With less than 8 GB you will need to load the "
            "dataset in chunks (pandas chunksize). This is handled in M2.",
        )
except Exception as exc:
    report("RAM check", WARN, str(exc))


# ===========================================================================
# CHECK 6 — Git is available on PATH
# ===========================================================================
print("\n[ Developer tools ]")
try:
    result = subprocess.run(
        ["git", "--version"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode == 0:
        report("git", PASS, result.stdout.strip())
    else:
        report(
            "git",
            WARN,
            "git command returned non-zero. Version control will not work.",
        )
except FileNotFoundError:
    report(
        "git",
        WARN,
        "git is not on your PATH. Install Git from https://git-scm.com/ "
        "to enable version control (required for the git commit in TASK 9).",
    )
except Exception as exc:
    report("git", WARN, str(exc))


# ===========================================================================
# SUMMARY
# ===========================================================================
print("\n" + "=" * 60)
print("  Summary")
print("=" * 60)

pass_count  = sum(1 for _, s in results if "PASS" in s)
warn_count  = sum(1 for _, s in results if "WARN" in s)
fail_count  = sum(1 for _, s in results if "FAIL" in s)

print(f"  {PASS}: {pass_count}   {WARN}: {warn_count}   {FAIL}: {fail_count}")

if has_fail:
    print(
        f"\n  {FAIL} One or more checks failed. Fix the issues above before "
        "continuing to M1.\n"
    )
    sys.exit(1)
elif warn_count > 0:
    print(
        f"\n  {WARN} All critical checks passed, but there are warnings above. "
        "Review them — they may cause problems in later phases.\n"
    )
else:
    print(f"\n  All checks passed! Your environment is ready for M1.\n")
