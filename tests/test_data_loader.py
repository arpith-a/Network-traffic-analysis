"""
tests/test_data_loader.py
-------------------------
Unit tests for data loading and preprocessing helper functions.

What it does:
  Tests the core functions in nta.data.loader using isolated, synthetic CSV files
  created inside pytest's temporary directory fixture (tmp_path).

Why this matters:
  Unit tests must be fast, reliable, and self-contained. They should never depend on
  gigabytes of external dataset files being present on disk.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from nta.data.loader import (
    clean_column_names,
    iter_chunks,
    read_csv_robust,
    validate_schema,
)


def test_clean_column_names_strips_and_collapses_whitespace() -> None:
    """Test (a): clean_column_names strips whitespace and collapses internal spaces."""
    messy_columns = [
        "  Flow ID  ",
        " Source   IP  ",
        "Destination    Port",
        "   Timestamp   ",
        "Label",
    ]
    expected = [
        "Flow ID",
        "Source IP",
        "Destination Port",
        "Timestamp",
        "Label",
    ]
    cleaned = clean_column_names(messy_columns)
    assert cleaned == expected, f"Expected {expected}, got {cleaned}"
    # Verify casing and words were preserved
    assert cleaned[0] == "Flow ID"
    assert cleaned[1] == "Source IP"


def test_validate_schema_reports_correctly() -> None:
    """Test (b): validate_schema returns (True, []) when complete and (False, missing) otherwise."""
    columns = ["Flow ID", "Source IP", "Destination IP", "Timestamp", "Label"]

    # All required exist
    ok_valid, missing_valid = validate_schema(columns, ["Flow ID", "Label"])
    assert ok_valid is True
    assert missing_valid == []

    # Some required are missing
    ok_invalid, missing_invalid = validate_schema(
        columns, ["Flow ID", "Nonexistent Column", "Timestamp", "Missing Key"]
    )
    assert ok_invalid is False
    assert missing_invalid == ["Nonexistent Column", "Missing Key"]


def test_read_csv_robust_handles_utf8_and_latin1_bytes(tmp_path: Path) -> None:
    """Test (c): read_csv_robust reads UTF-8 and latin-1 files containing non-UTF-8 bytes."""
    # 1. Standard UTF-8 CSV
    utf8_file = tmp_path / "valid_utf8.csv"
    utf8_file.write_text("Flow ID,Label\n1,BENIGN\n2,BENIGN\n", encoding="utf-8")

    df_utf8 = read_csv_robust(utf8_file)
    assert len(df_utf8) == 2
    assert list(df_utf8.columns) == ["Flow ID", "Label"]

    # 2. Binary latin-1 CSV containing byte 0x96 (invalid start byte in UTF-8)
    latin1_file = tmp_path / "latin1_with_byte96.csv"
    raw_bytes = b"Flow ID,Label\n1,Web Attack \x96 Brute Force\n2,BENIGN\n"
    latin1_file.write_bytes(raw_bytes)

    # Must not crash and should read with fallback
    df_latin1 = read_csv_robust(latin1_file)
    assert len(df_latin1) == 2
    assert "Web Attack" in df_latin1.iloc[0]["Label"]


def test_iter_chunks_yields_cleaned_columns_and_all_rows(tmp_path: Path) -> None:
    """Test (d): iter_chunks yields cleaned column names and reads exactly all rows."""
    test_file = tmp_path / "chunks_test.csv"
    header = "  Flow ID  ,  Source IP  ,   Label  \n"
    rows = "".join(f"{i},192.168.1.{i},BENIGN\n" for i in range(1, 26))
    test_file.write_text(header + rows, encoding="utf-8")

    chunks = list(iter_chunks(test_file, chunksize=7))

    assert len(chunks) == 4  # 7 + 7 + 7 + 4 = 25
    total_rows = sum(len(c) for c in chunks)
    assert total_rows == 25

    for chunk in chunks:
        assert list(chunk.columns) == ["Flow ID", "Source IP", "Label"]


def test_duplicate_headers_are_detectable(tmp_path: Path) -> None:
    """Test (e): A CSV with a duplicated header is handled and the duplicate is detectable."""
    dup_file = tmp_path / "duplicate_headers.csv"
    # When columns have identical names, pandas automatically renames duplicates (e.g. Flow ID.1)
    dup_file.write_text("Flow ID,Source Port,Flow ID\n1,80,100\n2,443,200\n", encoding="utf-8")

    # Read the raw header line directly
    with dup_file.open("r", encoding="utf-8") as fh:
        raw_header_line = fh.readline().strip()
    raw_header_cols = [c.strip() for c in raw_header_line.split(",")]

    # Detect duplicates in the raw header list
    has_duplicates = len(raw_header_cols) != len(set(raw_header_cols))
    assert has_duplicates is True
    assert raw_header_cols.count("Flow ID") == 2

    # When read by pandas, the duplicate gets '.1' appended
    df = read_csv_robust(dup_file)
    cleaned = clean_column_names(df.columns)
    assert any(".1" in col for col in cleaned)

    # Also test duplicates introduced by whitespace differences: 'Col' and ' Col '
    ws_dup_file = tmp_path / "ws_duplicate_headers.csv"
    ws_dup_file.write_text("Col,Other, Col \n1,2,3\n", encoding="utf-8")
    df_ws = read_csv_robust(ws_dup_file)
    cleaned_ws = clean_column_names(df_ws.columns)
    # After cleaning, both become 'Col'
    assert cleaned_ws.count("Col") == 2
