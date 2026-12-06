#!/usr/bin/env python3
"""Offline paired student-bootstrap analysis for a configurable GEPA evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from roars_pipeline.evaluate_by_modality import cohen_kappa  # noqa: E402


BASELINE = "dspy_author_zero_shot"


@dataclass(frozen=True)
class Record:
    student: str
    target: int
    predictions: dict[str, int]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Missing prediction file: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return rows


def load_records(eval_dir: Path, dataset: str, programs: list[str]) -> list[Record]:
    dataset_dir = eval_dir / dataset
    names = [BASELINE, *programs]
    rows_by_program = {
        name: read_jsonl(dataset_dir / f"{name}_predictions.jsonl") for name in names
    }
    baseline_rows = rows_by_program[BASELINE]
    if not baseline_rows:
        raise ValueError(f"No baseline predictions for {dataset}")
    identity_fields = ("index", "student", "group_key", "target")
    records: list[Record] = []
    for program, rows in rows_by_program.items():
        if len(rows) != len(baseline_rows):
            raise ValueError(
                f"Prediction count mismatch for {dataset}/{program}: "
                f"baseline={len(baseline_rows)}, program={len(rows)}"
            )
    for position, baseline_row in enumerate(baseline_rows):
        student = str(baseline_row.get("student", "")).strip()
        if not student:
            raise ValueError(f"Missing student in {dataset} row {position}")
        target = int(baseline_row["target"])
        if target not in {0, 1, 2}:
            raise ValueError(f"Invalid target in {dataset} row {position}: {target!r}")
        predictions: dict[str, int] = {}
        for program, rows in rows_by_program.items():
            row = rows[position]
            for field in identity_fields:
                if row.get(field) != baseline_row.get(field):
                    raise ValueError(
                        f"Unpaired {dataset}/{program} row {position}: {field} differs"
                    )
            prediction = row.get("prediction")
            if prediction not in {0, 1, 2}:
                raise ValueError(
                    f"Invalid or unparsed prediction in {dataset}/{program} "
                    f"row {position}: {prediction!r}; error={row.get('error')!r}"
                )
            predictions[program] = int(prediction)
        records.append(Record(student=student, target=target, predictions=predictions))
    return records


def qwk(records: Iterable[Record], program: str) -> float:
    return float(
        cohen_kappa(
            [(record.target, record.predictions[program]) for record in records],
            [0, 1, 2],
            "quadratic",
        )
    )


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def bootstrap(
    records: list[Record], programs: list[str], iterations: int, seed: int
) -> list[dict[str, Any]]:
    by_student: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_student[record.student].append(record)
    students = sorted(by_student)
    if len(students) < 2:
        raise ValueError("At least two students are required for student bootstrap")
    baseline_qwk = qwk(records, BASELINE)
    program_qwks = {program: qwk(records, program) for program in programs}
    deltas = {program: [] for program in programs}
    rng = random.Random(seed)
    for _ in range(iterations):
        sampled = rng.choices(students, k=len(students))
        sampled_records = [record for student in sampled for record in by_student[student]]
        sampled_baseline = qwk(sampled_records, BASELINE)
        for program in programs:
            deltas[program].append(qwk(sampled_records, program) - sampled_baseline)
    output: list[dict[str, Any]] = []
    for program in programs:
        values = deltas[program]
        output.append(
            {
                "program": program,
                "n_rows": len(records),
                "n_students": len(students),
                "zero_shot_qwk": baseline_qwk,
                "gepa_qwk": program_qwks[program],
                "delta_qwk": program_qwks[program] - baseline_qwk,
                "ci_95_low": percentile(values, 0.025),
                "ci_95_high": percentile(values, 0.975),
                "p_value_one_sided": (1 + sum(value <= 0 for value in values))
                / (iterations + 1),
            }
        )
    return output


def holm_adjust(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    adjusted = [0.0] * len(values)
    previous = 0.0
    for rank, (index, value) in enumerate(ordered):
        previous = max(previous, min(1.0, (len(values) - rank) * value))
        adjusted[index] = previous
    return adjusted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.iterations < 1:
        raise SystemExit("--iterations must be positive")
    if not 0 < args.alpha < 1:
        raise SystemExit("--alpha must be between 0 and 1")
    eval_dir = args.evaluation_dir.resolve()
    output_dir = (args.output_dir or eval_dir).resolve()
    summary_path = eval_dir / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"Missing evaluation summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    datasets = list(summary.get("datasets", {}))
    programs = [name for name in summary.get("programs", {}) if name.startswith("gepa_")]
    if not datasets or not programs or BASELINE not in summary.get("programs", {}):
        raise SystemExit(
            "Evaluation summary must contain datasets, dspy_author_zero_shot, and GEPA programs"
        )

    results: list[dict[str, Any]] = []
    try:
        for index, dataset in enumerate(datasets):
            records = load_records(eval_dir, dataset, programs)
            for row in bootstrap(records, programs, args.iterations, args.seed + index):
                results.append({"dataset": dataset, **row})
    except ValueError as exc:
        raise SystemExit(f"Significance analysis failed: {exc}") from exc

    adjusted = holm_adjust([row["p_value_one_sided"] for row in results])
    total_tests = len(results)
    for row, adjusted_value in zip(results, adjusted):
        row["significant_raw"] = row["p_value_one_sided"] < args.alpha
        row["p_value_holm"] = adjusted_value
        row["significant_holm"] = adjusted_value < args.alpha

    output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(results[0])
    with (output_dir / "significance.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)

    by_key = {(row["dataset"], row["program"]): row for row in results}
    headers = ["Evaluation set", "Author zero-shot", *programs]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---" + "|---:" * (len(headers) - 1) + "|",
    ]
    for dataset in datasets:
        first = by_key[(dataset, programs[0])]
        cells = [f"{first['zero_shot_qwk']:.4f}"]
        for program in programs:
            row = by_key[(dataset, program)]
            marker = "*" if row["significant_raw"] else ""
            cells.append(
                f"{row['gepa_qwk']:.4f}{marker} (p={row['p_value_one_sided']:.4f})"
            )
        lines.append(f"| {dataset} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "`*` Raw one-sided paired student-bootstrap p < 0.05 versus author zero-shot.",
            f"Holm-adjusted values across all {total_tests} comparisons are in `significance.csv` and `significance.json`.",
        ]
    )
    (output_dir / "significance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = {
        "analysis": "dynamic paired student-cluster bootstrap",
        "llm_calls": 0,
        "iterations_per_evaluation_set": args.iterations,
        "random_seed": args.seed,
        "alpha": args.alpha,
        "number_of_comparisons": total_tests,
        "resampling_unit": "student",
        "invalid_prediction_policy": "fail analysis and identify the dataset/program/row",
        "multiple_comparison_correction": "Holm across every configured evaluation-set x GEPA-program comparison",
        "results": results,
    }
    (output_dir / "significance.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print((output_dir / "significance.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
