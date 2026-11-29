#!/usr/bin/env python3
"""Run paired bootstrap significance tests for the full DSPy-GEPA table.

For each evaluation set, one set of student-level bootstrap samples is shared
by author zero-shot and all six GEPA programs. Every GEPA cell is compared
with the zero-shot result in its own evaluation row, producing 36 tests.

This analysis is offline and makes no LLM calls. The one-sided bootstrap
p-value is ``(1 + count(delta QWK <= 0)) / (iterations + 1)``. Raw p-values
match the cell-wise convention used in the paper's fine-tuning table; Holm
adjustments across all 36 tests are also recorded for transparency.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from roars_pipeline.evaluate_by_modality import cohen_kappa  # noqa: E402


DEFAULT_EVALUATION_DIR = (
    PROJECT_ROOT
    / "outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z"
)
DEFAULT_WHISPER_COLUMN_DIR = (
    PROJECT_ROOT
    / "outputs/prompt_evaluation/dspy_gepa_whisper_five_eval_luna_none_temp0_20260920T163341Z"
)
DEFAULT_WHISPER_ROW_DIR = (
    PROJECT_ROOT
    / "outputs/prompt_evaluation/dspy_gepa_five_prompts_whisper_eval_luna_none_temp0_20260920T164022Z"
)
DEFAULT_WHISPER_AUTHOR_MANUAL_DIR = (
    PROJECT_ROOT
    / "outputs/prompt_evaluation/dspy_gepa_manual_author_whisper_eval_luna_none_temp0_20260920T165331Z"
)

DATASETS = {
    "manual_original": "Manual/original",
    "gpt4o_context": "GPT-4o context",
    "gpt4o_no_prompt": "GPT-4o no prompt",
    "qwen3tts_parakeet": "Qwen3TTS to Parakeet",
    "qwen3tts_qwen3asr": "Qwen3TTS to Qwen3ASR",
    "whisper": "Whisper large-v3",
}

PROGRAMS = {
    "gepa_manual": "Manual",
    "gepa_gpt4o_context": "GPT-4o context",
    "gepa_gpt4o_no_prompt": "GPT-4o no prompt",
    "gepa_qwen3tts_parakeet": "Parakeet",
    "gepa_qwen3tts_qwen3asr": "Qwen3ASR",
    "gepa_whisper": "Whisper",
}

# Keep all 36 comparisons in CSV/JSON, but present the paper-facing subset in
# the compact Markdown table.
TABLE_DATASETS = (
    "manual_original",
    "gpt4o_context",
    "whisper",
    "gpt4o_no_prompt",
    "qwen3tts_qwen3asr",
)
TABLE_PROGRAMS = (
    "gepa_manual",
    "gepa_whisper",
    "gepa_qwen3tts_qwen3asr",
)

ZERO_SHOT_PROGRAM = "dspy_author_zero_shot"


@dataclass(frozen=True)
class EvaluationRecord:
    student: str
    target: int
    predictions: dict[str, int]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    rows: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return rows


def prediction_paths(
    evaluation_dir: Path,
    whisper_column_dir: Path,
    whisper_row_dir: Path,
    whisper_author_manual_dir: Path,
    dataset: str,
) -> dict[str, Path]:
    """Locate the saved predictions that make up the consolidated 6x6 table."""
    if dataset == "whisper":
        return {
            ZERO_SHOT_PROGRAM: whisper_author_manual_dir
            / dataset
            / f"{ZERO_SHOT_PROGRAM}_predictions.jsonl",
            "gepa_manual": whisper_author_manual_dir
            / dataset
            / "gepa_manual_predictions.jsonl",
            **{
                program: whisper_row_dir
                / dataset
                / f"{program}_predictions.jsonl"
                for program in PROGRAMS
                if program != "gepa_manual"
            },
        }

    dataset_dir = evaluation_dir / dataset
    return {
        ZERO_SHOT_PROGRAM: dataset_dir / f"{ZERO_SHOT_PROGRAM}_predictions.jsonl",
        **{
            program: dataset_dir / f"{program}_predictions.jsonl"
            for program in PROGRAMS
            if program != "gepa_whisper"
        },
        "gepa_whisper": whisper_column_dir
        / dataset
        / "gepa_whisper_predictions.jsonl",
    }


def load_evaluation_records(
    paths: dict[str, Path], dataset: str
) -> tuple[list[EvaluationRecord], dict[str, object]]:
    rows_by_program = {program: read_jsonl(path) for program, path in paths.items()}
    baseline_rows = rows_by_program[ZERO_SHOT_PROGRAM]
    identity_fields = ("index", "student", "group_key", "target")
    records: list[EvaluationRecord] = []

    for program, rows in rows_by_program.items():
        if len(rows) != len(baseline_rows):
            raise ValueError(
                f"Prediction count mismatch for {dataset}/{program}: "
                f"zero-shot={len(baseline_rows)}, program={len(rows)}"
            )

    for position, baseline_row in enumerate(baseline_rows):
        student = str(baseline_row.get("student", "")).strip()
        if not student:
            raise ValueError(f"Missing student identifier in {dataset} row {position}")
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
                    f"Invalid prediction in {dataset}/{program} row {position}: "
                    f"{prediction!r}"
                )
            predictions[program] = int(prediction)
        records.append(EvaluationRecord(student, target, predictions))

    provenance = {
        program: {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "sha256": sha256(path),
        }
        for program, path in paths.items()
    }
    return records, provenance


def qwk(records: Iterable[EvaluationRecord], program: str) -> float:
    pairs = [(record.target, record.predictions[program]) for record in records]
    return float(cohen_kappa(pairs, [0, 1, 2], "quadratic"))


def percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot calculate a percentile of an empty collection")
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def bootstrap_evaluation_set(
    records: list[EvaluationRecord], iterations: int, seed: int
) -> list[dict[str, float | int | str]]:
    """Use the same student samples for zero-shot and all six GEPA programs."""
    if iterations < 1:
        raise ValueError("iterations must be positive")
    by_student: dict[str, list[EvaluationRecord]] = defaultdict(list)
    for record in records:
        by_student[record.student].append(record)
    students = sorted(by_student)
    if len(students) < 2:
        raise ValueError("At least two students are required for a student bootstrap")

    baseline_qwk = qwk(records, ZERO_SHOT_PROGRAM)
    program_qwks = {program: qwk(records, program) for program in PROGRAMS}
    differences = {program: [] for program in PROGRAMS}
    rng = random.Random(seed)

    for _ in range(iterations):
        sampled_students = rng.choices(students, k=len(students))
        sampled_records = [
            record
            for student in sampled_students
            for record in by_student[student]
        ]
        sampled_baseline_qwk = qwk(sampled_records, ZERO_SHOT_PROGRAM)
        for program in PROGRAMS:
            differences[program].append(
                qwk(sampled_records, program) - sampled_baseline_qwk
            )

    results: list[dict[str, float | int | str]] = []
    for program, program_label in PROGRAMS.items():
        program_differences = sorted(differences[program])
        p_value = (
            1 + sum(difference <= 0.0 for difference in program_differences)
        ) / (iterations + 1)
        results.append(
            {
                "program": program,
                "program_label": program_label,
                "n_rows": len(records),
                "n_students": len(students),
                "zero_shot_qwk": baseline_qwk,
                "gepa_qwk": program_qwks[program],
                "delta_qwk": program_qwks[program] - baseline_qwk,
                "ci_95_low": percentile(program_differences, 0.025),
                "ci_95_high": percentile(program_differences, 0.975),
                "p_value_one_sided": p_value,
            }
        )
    return results


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm family-wise-error adjusted p-values in original order."""
    count = len(p_values)
    ordered = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * count
    previous = 0.0
    for rank, (original_index, p_value) in enumerate(ordered):
        candidate = min(1.0, (count - rank) * p_value)
        previous = max(previous, candidate)
        adjusted[original_index] = previous
    return adjusted


def format_p_value(value: float) -> str:
    return f"{value:.4f}"


def write_results(
    output_dir: Path,
    results: list[dict[str, object]],
    provenance: dict[str, dict[str, object]],
    iterations: int,
    seed: int,
    alpha: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "condition",
        "program",
        "program_label",
        "n_rows",
        "n_students",
        "zero_shot_qwk",
        "gepa_qwk",
        "delta_qwk",
        "ci_95_low",
        "ci_95_high",
        "p_value_one_sided",
        "significant_raw",
        "p_value_holm_36",
        "significant_holm_36",
    ]
    with (output_dir / "significance.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in results)

    by_key = {(row["dataset"], row["program"]): row for row in results}
    markdown = [
        "| Evaluation condition | Author zero-shot | Manual | Whisper | Qwen3ASR |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset in TABLE_DATASETS:
        condition = DATASETS[dataset]
        first = by_key[(dataset, next(iter(PROGRAMS)))]
        cells = [f"{float(first['zero_shot_qwk']):.4f}"]
        for program in TABLE_PROGRAMS:
            row = by_key[(dataset, program)]
            marker = "*" if row["significant_raw"] else ""
            cells.append(
                f"{float(row['gepa_qwk']):.4f}{marker} "
                f"(p={format_p_value(float(row['p_value_one_sided']))})"
            )
        markdown.append(f"| {condition} | " + " | ".join(cells) + " |")
    markdown.extend(
        [
            "",
            "`*` Raw one-sided paired-bootstrap p < 0.05 versus author zero-shot in the same row.",
            "Holm-adjusted values across all 36 cells are recorded in `significance.csv` and `significance.json`.",
        ]
    )
    (output_dir / "significance.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")

    report = {
        "analysis": "cell-wise paired student-cluster bootstrap for the full 6x6 GEPA table",
        "llm_calls": 0,
        "iterations_per_evaluation_set": iterations,
        "total_bootstrap_evaluation_sets": iterations * len(DATASETS),
        "random_seed": seed,
        "dataset_seed_rule": "random_seed + zero-based dataset index",
        "confidence_interval": "95% two-sided percentile bootstrap interval",
        "one_sided_hypothesis": "each GEPA cell QWK > author zero-shot QWK in the same evaluation row",
        "p_value_formula": "(1 + count(bootstrap delta_qwk <= 0)) / (iterations + 1)",
        "raw_significance_rule": "one-sided p < alpha; matches the paper's cell-wise fine-tuning convention",
        "multiple_comparison_correction": "Holm correction across all 36 cell-wise tests, reported separately",
        "alpha": alpha,
        "resampling_unit": "student; all responses for a sampled student stay together",
        "pairing": "within an evaluation set, every iteration uses the same sampled students for zero-shot and all six GEPA programs",
        "inputs": provenance,
        "results": results,
    }
    (output_dir / "significance.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, default=DEFAULT_EVALUATION_DIR)
    parser.add_argument(
        "--whisper-column-dir", type=Path, default=DEFAULT_WHISPER_COLUMN_DIR
    )
    parser.add_argument("--whisper-row-dir", type=Path, default=DEFAULT_WHISPER_ROW_DIR)
    parser.add_argument(
        "--whisper-author-manual-dir",
        type=Path,
        default=DEFAULT_WHISPER_AUTHOR_MANUAL_DIR,
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.alpha < 1.0:
        raise SystemExit("--alpha must be between 0 and 1")
    if args.iterations < 1:
        raise SystemExit("--iterations must be positive")
    evaluation_dir = args.evaluation_dir.resolve()
    whisper_column_dir = args.whisper_column_dir.resolve()
    whisper_row_dir = args.whisper_row_dir.resolve()
    whisper_author_manual_dir = args.whisper_author_manual_dir.resolve()
    output_dir = (args.output_dir or evaluation_dir).resolve()

    results: list[dict[str, object]] = []
    provenance: dict[str, dict[str, object]] = {}
    for dataset_index, (dataset, condition) in enumerate(DATASETS.items()):
        paths = prediction_paths(
            evaluation_dir,
            whisper_column_dir,
            whisper_row_dir,
            whisper_author_manual_dir,
            dataset,
        )
        records, dataset_provenance = load_evaluation_records(paths, dataset)
        dataset_results = bootstrap_evaluation_set(
            records,
            iterations=args.iterations,
            seed=args.seed + dataset_index,
        )
        for result in dataset_results:
            results.append({"dataset": dataset, "condition": condition, **result})
        provenance[dataset] = {
            "condition": condition,
            "n_rows": len(records),
            "n_students": len({record.student for record in records}),
            "prediction_files": dataset_provenance,
        }

    adjusted = holm_adjust([float(row["p_value_one_sided"]) for row in results])
    for row, adjusted_p_value in zip(results, adjusted):
        row["significant_raw"] = float(row["p_value_one_sided"]) < args.alpha
        row["p_value_holm_36"] = adjusted_p_value
        row["significant_holm_36"] = adjusted_p_value < args.alpha

    write_results(output_dir, results, provenance, args.iterations, args.seed, args.alpha)
    print((output_dir / "significance.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
