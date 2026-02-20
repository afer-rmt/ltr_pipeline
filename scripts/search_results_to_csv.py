#!/usr/bin/env python3
"""Convert job_{i}.json search results into a flat CSV.

Output columns:
- job_id
- candidate_id
- rank
- label
- score
- all keys found under candidate["XGBoost_features"]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def iter_job_json_files(input_dir: Path) -> list[Path]:
    """Return sorted job result files, excluding metadata files."""
    files = sorted(input_dir.glob("job_*.json"))
    return [p for p in files if not p.stem.endswith("_meta")]


def load_rows_and_feature_names(files: list[Path]) -> tuple[list[dict[str, Any]], list[str]]:
    """Load candidate rows and collect full XGBoost feature set."""
    rows: list[dict[str, Any]] = []
    feature_names: set[str] = set()

    for file_path in files:
        with file_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        job_id = payload.get("job_id")
        candidates = payload.get("candidates", [])
        if not isinstance(candidates, list):
            continue

        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue

            xgb = candidate.get("XGBoost_features", {})
            if not isinstance(xgb, dict):
                xgb = {}

            feature_names.update(xgb.keys())
            row = {
                "job_id": job_id,
                "candidate_id": candidate.get("document_id")
                or candidate.get("candidate_id")
                or candidate.get("id"),
                "rank": candidate.get("rank"),
                "label": candidate.get("label"),
                "score": candidate.get("score"),
            }
            for key, value in xgb.items():
                row[key] = value
            rows.append(row)

    return rows, sorted(feature_names)


def write_csv(rows: list[dict[str, Any]], feature_names: list[str], output_csv: Path) -> None:
    """Write normalized rows to CSV."""
    base_columns = ["job_id", "candidate_id", "rank", "label", "score"]
    columns = base_columns + feature_names
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in columns})


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert job_{i}.json search result files into one CSV."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing job_{i}.json files",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Output CSV path",
    )
    args = parser.parse_args()

    files = iter_job_json_files(args.input_dir)
    if not files:
        print(f"No job_*.json files found in {args.input_dir}")
        return 1

    rows, feature_names = load_rows_and_feature_names(files)
    if not rows:
        print("No candidate rows found in input files")
        return 1

    write_csv(rows, feature_names, args.output_csv)
    print(f"Input files: {len(files)}")
    print(f"Rows written: {len(rows)}")
    print(f"XGBoost feature columns: {len(feature_names)}")
    print(f"CSV saved to: {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
