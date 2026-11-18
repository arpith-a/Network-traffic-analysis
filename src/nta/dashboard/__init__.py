"""
src/nta/dashboard/__init__.py
----------------------------
Dashboard package for Network Traffic Analyzer (NTA) (MVP Step M6).

Provides the interactive Streamlit user interface (`app.py`) and associated
data filtering, formatting, and visualization helpers (`helpers.py`).
"""

from nta.dashboard.helpers import (
    filter_predictions_df,
    format_bytes,
    prepare_download_csv,
)

__all__ = [
    "filter_predictions_df",
    "format_bytes",
    "prepare_download_csv",
]
