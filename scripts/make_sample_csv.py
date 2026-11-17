"""
scripts/make_sample_csv.py
--------------------------
Extracts a small, byte-faithful sample CSV of unseen test network flows from
the raw CIC-IDS2017 files for testing the future Streamlit upload and inference
pipeline in the MVP.

The script selects flows strictly from the chronological TEST split (up to 400
BENIGN and up to 150 per attack label), sorts them chronologically by timestamp,
and copies the exact raw lines from the original raw CSV files using Latin-1
encoding. This preserves the original raw file format, including leading whitespace
in column headers and duplicate column names, ensuring realistic end-to-end testing
without data leakage.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Set, Tuple

import joblib
import pandas as pd

from nta.config import get_config, get_path
from nta.data.loader import list_dataset_files
from nta.logger import get_logger

logger = get_logger("nta.make_sample_csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a realistic sample CSV of unseen test flows from CIC-IDS2017."
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Path to output sample CSV (default: data/samples/sample_unseen_flows.csv).",
    )
    parser.add_argument(
        "--max-benign",
        type=int,
        default=400,
        help="Maximum BENIGN flows to sample from test split (default: 400).",
    )
    parser.add_argument(
        "--max-per-attack",
        type=int,
        default=150,
        help="Maximum flows per attack label to sample from test split (default: 150).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42).",
    )
    return parser.parse_args()


def make_sample_csv(
    meta_path: Path,
    output_path: Path,
    max_benign: int = 400,
    max_per_attack: int = 150,
    random_state: int = 42,
) -> None:
    logger.info("Loading metadata from %s", meta_path)
    meta_df: pd.DataFrame = joblib.load(meta_path)

    # 1. Filter exclusively to chronological TEST split
    if "chrono_split" not in meta_df.columns:
        raise ValueError("Metadata does not contain 'chrono_split' column.")

    test_meta = meta_df[meta_df["chrono_split"] == "test"].copy()
    logger.info("Total test split rows available: %d", len(test_meta))

    # 2. Sample per label
    sampled_indices: List[int] = []
    labels = test_meta["Label"].unique()

    for lbl in sorted(labels):
        group = test_meta[test_meta["Label"] == lbl]
        quota = max_benign if lbl == "BENIGN" else max_per_attack
        sample_size = min(quota, len(group))
        if sample_size > 0:
            sampled_grp = group.sample(n=sample_size, random_state=random_state)
            sampled_indices.extend(sampled_grp.index.tolist())

    selected_meta = test_meta.loc[sampled_indices].copy()

    # 3. Sort chronologically by timestamp, then by original file_row
    selected_meta = selected_meta.sort_values(by=["timestamp", "file_row"])
    logger.info("Selected %d sample flows across %d labels.", len(selected_meta), len(labels))

    # Build file lookup: filename -> absolute Path
    raw_files = list_dataset_files()
    file_map: Dict[str, Path] = {f.name: f for f in raw_files}

    # Map: source_file -> dict of {file_row: list of output_order_indices}
    requests_by_file: Dict[str, Dict[int, List[int]]] = {}
    for order_idx, (_, row) in enumerate(selected_meta.iterrows()):
        src = str(row["source_file"])
        frow = int(row["file_row"])
        if src not in requests_by_file:
            requests_by_file[src] = {}
        if frow not in requests_by_file[src]:
            requests_by_file[src][frow] = []
        requests_by_file[src][frow].append(order_idx)

    # Pre-allocate output lines container
    total_selected = len(selected_meta)
    ordered_lines: List[str] = [""] * total_selected
    header_line: str = ""

    # 4. Read original lines byte-faithfully using Latin-1
    for src_name, row_map in requests_by_file.items():
        if src_name not in file_map:
            raise FileNotFoundError(f"Raw source file '{src_name}' not found in data/raw.")

        src_path = file_map[src_name]
        logger.info("Extracting %d rows from %s", len(row_map), src_name)

        needed_rows: Set[int] = set(row_map.keys())
        found_in_file = 0

        with open(src_path, "r", encoding="latin-1") as f:
            for line_idx, line in enumerate(f):
                if line_idx == 0:
                    if not header_line:
                        header_line = line
                    continue

                file_row = line_idx - 1
                if file_row in needed_rows:
                    for out_idx in row_map[file_row]:
                        ordered_lines[out_idx] = line
                    found_in_file += 1
                    if found_in_file == len(needed_rows):
                        break

    # 5. Write to output CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="latin-1") as out_f:
        out_f.write(header_line)
        for line in ordered_lines:
            out_f.write(line)

    file_size_bytes = output_path.stat().st_size
    file_size_mb = file_size_bytes / (1024 * 1024)

    print("=" * 80)
    print("  SAMPLE CSV GENERATION COMPLETED (M2)")
    print("=" * 80)
    print(f"Output file path : {output_path}")
    print(f"File size        : {file_size_bytes:,} bytes ({file_size_mb:.2f} MB)")
    print(f"Total flows      : {len(selected_meta):,}")
    print("\nPer-label breakdown in sample:")
    counts = selected_meta["Label"].value_counts()
    for lbl, cnt in counts.items():
        print(f"  {lbl:<32}: {cnt:>5}")
    print("=" * 80)


def main() -> None:
    args = parse_args()
    processed_dir = get_path("processed_data_dir")
    meta_path = processed_dir / "clean_meta.joblib"

    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata file '{meta_path}' not found. Run scripts/build_dataset.py first."
        )

    if args.output_csv is not None:
        out_path = args.output_csv
    else:
        samples_dir = get_path("samples_dir")
        out_path = samples_dir / "sample_unseen_flows.csv"

    make_sample_csv(
        meta_path=meta_path,
        output_path=out_path,
        max_benign=args.max_benign,
        max_per_attack=args.max_per_attack,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
