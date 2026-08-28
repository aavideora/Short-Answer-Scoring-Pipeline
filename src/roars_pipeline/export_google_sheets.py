#!/usr/bin/env python3
"""
Prepare metric rows for upsert into a Google Sheets workbook.

This script does not contact Google. It converts the local metric CSV outputs
into a small JSON payload matching a `Results`/`ROARS_per_class_results`-style
tab schema, for import into that sheet by whatever process actually writes to
it. Defaults target the shared ROARS spreadsheet; pass --metrics-dir plus
--output (and, if the target sheet uses different tab names or lives at a
different URL, --spreadsheet-id/--spreadsheet-url/--results-sheet-name/
--per-class-sheet-name) to build a payload for a different sheet instead --
e.g. a separate sheet for celerai-derived runs, kept apart from the shared
ROARS one.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from roars_pipeline import config
from roars_pipeline.export_workbook import build_per_class_rows, build_summary_rows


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
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Defaults to {config.GOOGLE_SHEETS_PAYLOAD_PATH} only when --metrics-dir is left at "
        "its default; required otherwise, to avoid overwriting the checked-in ROARS payload.",
    )
    parser.add_argument("--metrics-dir", type=Path, default=config.EVAL_DIR)
    parser.add_argument("--spreadsheet-id", default=config.SPREADSHEET_ID)
    parser.add_argument("--spreadsheet-url", default=config.SPREADSHEET_URL)
    parser.add_argument("--results-sheet-name", default=config.RESULTS_SHEET)
    parser.add_argument("--per-class-sheet-name", default=config.PER_CLASS_SHEET)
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


def build_payload(
    run_name: str,
    metrics_dir: Path = config.EVAL_DIR,
    spreadsheet_id: str = config.SPREADSHEET_ID,
    spreadsheet_url: str = config.SPREADSHEET_URL,
    results_sheet: str = config.RESULTS_SHEET,
    per_class_sheet: str = config.PER_CLASS_SHEET,
) -> dict[str, object]:
    summary_rows = [
        asdict(row)
        for row in build_summary_rows(metrics_dir)
        if row.selected_run_name == run_name
    ]
    per_class_rows = [
        asdict(row)
        for row in build_per_class_rows(metrics_dir)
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
        "spreadsheet_id": spreadsheet_id,
        "spreadsheet_url": spreadsheet_url,
        "upsert_key": "run_id",
        "run_name": run_name,
        "sheets": {
            results_sheet: {
                "columns": RESULTS_COLUMNS,
                "rows": [ordered_row(row, RESULTS_COLUMNS) for row in summary_rows],
            },
            per_class_sheet: {
                "columns": PER_CLASS_COLUMNS,
                "rows": [ordered_row(row, PER_CLASS_COLUMNS) for row in per_class_rows],
            },
        },
    }


def main() -> None:
    args = parse_args()
    output_path = args.output
    if output_path is None:
        if args.metrics_dir != config.EVAL_DIR:
            raise ValueError(
                "--output must be specified explicitly when --metrics-dir is not the default "
                f"({config.EVAL_DIR}), to avoid overwriting the checked-in ROARS payload."
            )
        output_path = config.GOOGLE_SHEETS_PAYLOAD_PATH

    payload = build_payload(
        args.run_name,
        metrics_dir=args.metrics_dir,
        spreadsheet_id=args.spreadsheet_id,
        spreadsheet_url=args.spreadsheet_url,
        results_sheet=args.results_sheet_name,
        per_class_sheet=args.per_class_sheet_name,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    results_count = len(payload["sheets"][args.results_sheet_name]["rows"])
    per_class_count = len(payload["sheets"][args.per_class_sheet_name]["rows"])
    print(f"Wrote Google Sheets payload to: {output_path}")
    print(f"{args.results_sheet_name} rows: {results_count}")
    print(f"{args.per_class_sheet_name} rows: {per_class_count}")
    print("Write policy: upsert by run_id; do not append duplicate run IDs.")


if __name__ == "__main__":
    main()
