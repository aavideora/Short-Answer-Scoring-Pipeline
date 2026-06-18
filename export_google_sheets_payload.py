#!/usr/bin/env python3
"""
Prepare ROARS metric rows for upsert into the shared Google Sheets workbook.

This script does not contact Google. It converts the local metric CSV outputs
into a small JSON payload matching the live `Results` and
`ROARS_per_class_results` tab schemas.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from export_roars_workbook import build_per_class_rows, build_summary_rows


SPREADSHEET_ID = "1jpwJNx-R6Gaa0J-FBx3fQzuDVzZM8moaB8Poj0CihIY"
SPREADSHEET_URL = (
    "https://docs.google.com/spreadsheets/d/"
    f"{SPREADSHEET_ID}/edit"
)
RESULTS_SHEET = "Results"
PER_CLASS_SHEET = "ROARS_per_class_results"
OUTPUT_PATH = Path("outputs/google_sheets/roars_google_sheets_payload.json")

RESULTS_COLUMNS = [
    "run_id",
    "date",
    "dataset",
    "condition",
    "task",
    "model",
    "setup",
    "prompt_style",
    "context",
    "n",
    "p",
    "r",
    "f1",
    "qwk",
    "partial_f1",
    "notes",
]

PER_CLASS_COLUMNS = [
    "run_id",
    "dataset",
    "condition",
    "task",
    "class",
    "support",
    "p",
    "r",
    "f1",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a Google Sheets upsert payload from ROARS metrics."
    )
    parser.add_argument(
        "--run-name",
        required=True,
        help="Run name used in llm_judge columns, for example qwen3_32b_fewshot_passage_v1.",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def normalize_run_token(run_name: str) -> str:
    return run_name.strip().replace("-", "_")


def matches_run_id(run_id: str, run_name: str) -> bool:
    token = normalize_run_token(run_name)
    return f"_{token}_" in run_id


def ordered_row(row: dict[str, object], columns: list[str]) -> list[object]:
    values = dict(row)
    if "label" in values and "class" not in values:
        values["class"] = values["label"]
    return [values.get(column, "") for column in columns]


def build_payload(run_name: str) -> dict[str, object]:
    summary_rows = [
        asdict(row)
        for row in build_summary_rows()
        if row.selected_run_name == run_name
    ]
    per_class_rows = [
        asdict(row)
        for row in build_per_class_rows()
        if matches_run_id(row.run_id, run_name)
    ]

    if not summary_rows:
        raise ValueError(
            f"No summary metric rows found for run {run_name!r}. "
            "Run the scoring and modality evaluation scripts first."
        )
    if not per_class_rows:
        raise ValueError(
            f"No per-class metric rows found for run {run_name!r}. "
            "Run the detailed modality evaluation script first."
        )

    return {
        "spreadsheet_id": SPREADSHEET_ID,
        "spreadsheet_url": SPREADSHEET_URL,
        "upsert_key": "run_id",
        "run_name": run_name,
        "sheets": {
            RESULTS_SHEET: {
                "columns": RESULTS_COLUMNS,
                "rows": [ordered_row(row, RESULTS_COLUMNS) for row in summary_rows],
            },
            PER_CLASS_SHEET: {
                "columns": PER_CLASS_COLUMNS,
                "rows": [ordered_row(row, PER_CLASS_COLUMNS) for row in per_class_rows],
            },
        },
    }


def main() -> None:
    args = parse_args()
    payload = build_payload(args.run_name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    results_count = len(payload["sheets"][RESULTS_SHEET]["rows"])
    per_class_count = len(payload["sheets"][PER_CLASS_SHEET]["rows"])
    print(f"Wrote Google Sheets payload to: {args.output}")
    print(f"{RESULTS_SHEET} rows: {results_count}")
    print(f"{PER_CLASS_SHEET} rows: {per_class_count}")
    print("Write policy: upsert by run_id; do not append duplicate run IDs.")


if __name__ == "__main__":
    main()
