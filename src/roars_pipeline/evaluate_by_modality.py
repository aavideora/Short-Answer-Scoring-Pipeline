#!/usr/bin/env python3
"""
Evaluate LLM-as-a-judge outputs after filtering by modality with per-class metrics.

Modalities are discovered from the data rather than assumed -- by default
(the ROARS dataset) that's `written`/`spoken`, written to their canonical
paths:
- outputs/eval/ROARS_llm_judge_metrics_detailed_written.csv
- outputs/eval/ROARS_llm_judge_metrics_detailed_spoken.csv

Any other modality value present in --input (e.g. the celerai dataset's
ASR/transcript-source names) gets its own CSV in --output-dir, named after
the modality. A modality/run/task combination with no scoreable rows (e.g.
celerai's blank 2class_human_groundtruth) is skipped with a note instead of
raising.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

from roars_pipeline import config


CANONICAL_OUTPUT_FILES = {
    "written": config.DETAILED_WRITTEN_METRICS_PATH,
    "spoken": config.DETAILED_SPOKEN_METRICS_PATH,
}

NON_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(modality: str) -> str:
    slug = NON_SLUG_RE.sub("_", modality.lower()).strip("_")
    return slug or "unknown"


def output_path_for_modality(modality: str, output_dir: Path, use_canonical: bool, dataset_name: str) -> Path:
    # Canonical ROARS paths are only reused for the default (unmodified) input/output
    # -- otherwise a custom run (e.g. the celerai-merged dataset) would silently
    # overwrite the checked-in ROARS reproducibility files for `written`/`spoken`.
    if use_canonical and modality in CANONICAL_OUTPUT_FILES:
        return CANONICAL_OUTPUT_FILES[modality]
    # The `<dataset>_llm_judge_metrics_detailed_<condition>.csv` naming (dataset prefix
    # included) matches what export_workbook.py's discover_metric_files() regex expects.
    return output_dir / f"{dataset_name}_llm_judge_metrics_detailed_{slugify(modality)}.csv"


def normalize_label(value: str | None) -> str:
    if value is None:
        return ""
    return value.strip()


def read_rows(input_path) -> list[dict[str, str]]:
    with input_path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def find_run_pairs(fieldnames: Iterable[str]) -> list[tuple[str, str, str]]:
    fields = list(fieldnames)
    two_prefix = "llm_judge_2class_"
    three_prefix = "llm_judge_3class_"

    two_class_runs = {
        column[len(two_prefix) :]: column for column in fields if column.startswith(two_prefix)
    }
    three_class_runs = {
        column[len(three_prefix) :]: column for column in fields if column.startswith(three_prefix)
    }

    run_pairs: list[tuple[str, str, str]] = []
    for run_name in sorted(set(two_class_runs) & set(three_class_runs)):
        run_pairs.append((run_name, two_class_runs[run_name], three_class_runs[run_name]))

    if "llm_judge_2class" in fields and "llm_judge_3class" in fields:
        run_pairs.append(("default", "llm_judge_2class", "llm_judge_3class"))

    return run_pairs


def filter_eval_rows(
    rows: Iterable[dict[str, str]],
    modality: str,
    gold_column: str,
    pred_column: str,
    allowed_labels: list[str],
) -> list[tuple[int, int]]:
    filtered: list[tuple[int, int]] = []
    for row in rows:
        if normalize_label(row.get(config.MODALITY_COLUMN, "")).lower() != modality:
            continue

        student_answer = normalize_label(row.get(config.STUDENT_ANSWER_COLUMN, ""))
        gold = normalize_label(row.get(gold_column, ""))
        pred = normalize_label(row.get(pred_column, ""))

        if not student_answer:
            continue
        if gold not in allowed_labels or pred not in allowed_labels:
            continue

        filtered.append((int(gold), int(pred)))
    return filtered


def precision_recall_f1_for_label(
    pairs: list[tuple[int, int]],
    label: int,
) -> tuple[float, float, float, int]:
    tp = sum(1 for gold, pred in pairs if gold == label and pred == label)
    fp = sum(1 for gold, pred in pairs if gold != label and pred == label)
    fn = sum(1 for gold, pred in pairs if gold == label and pred != label)
    support = sum(1 for gold, _ in pairs if gold == label)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1, support


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def weighted_average(values: list[float], weights: list[int]) -> float:
    total_weight = sum(weights)
    if not total_weight:
        return 0.0
    return sum(value * weight for value, weight in zip(values, weights)) / total_weight


def cohen_kappa(pairs: list[tuple[int, int]], labels: list[int], weighting: str) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0

    label_to_index = {label: index for index, label in enumerate(labels)}
    size = len(labels)
    matrix = [[0 for _ in range(size)] for _ in range(size)]

    for gold, pred in pairs:
        matrix[label_to_index[gold]][label_to_index[pred]] += 1

    row_totals = [sum(row) for row in matrix]
    col_totals = [sum(matrix[row][col] for row in range(size)) for col in range(size)]

    observed = 0.0
    expected = 0.0
    denominator = max(size - 1, 1)

    for i in range(size):
        for j in range(size):
            if weighting == "linear":
                weight = abs(i - j) / denominator
            elif weighting == "quadratic":
                weight = (abs(i - j) / denominator) ** 2
            else:
                raise ValueError(f"Unsupported weighting: {weighting}")

            observed += weight * matrix[i][j] / n
            expected += weight * (row_totals[i] / n) * (col_totals[j] / n)

    if expected >= 1.0:
        return 0.0
    return 1.0 - (observed / expected) if expected else 1.0


def compute_task_metrics(
    rows: list[dict[str, str]],
    modality: str,
    run_name: str,
    task_name: str,
    gold_column: str,
    pred_column: str,
    labels: list[str],
    kappa_weights: str,
) -> Optional[dict[str, object]]:
    pairs = filter_eval_rows(rows, modality, gold_column, pred_column, labels)
    if not pairs:
        return None

    numeric_labels = [int(label) for label in labels]
    per_label = {label: precision_recall_f1_for_label(pairs, label) for label in numeric_labels}

    precisions = [per_label[label][0] for label in numeric_labels]
    recalls = [per_label[label][1] for label in numeric_labels]
    f1s = [per_label[label][2] for label in numeric_labels]
    supports = [per_label[label][3] for label in numeric_labels]

    metrics: dict[str, object] = {
        "modality": modality,
        "run_name": run_name,
        "task": task_name,
        "gold_column": gold_column,
        "prediction_column": pred_column,
        "n_scored_rows": len(pairs),
        "precision_macro": average(precisions),
        "recall_macro": average(recalls),
        "f1_macro": average(f1s),
        "precision_weighted": weighted_average(precisions, supports),
        "recall_weighted": weighted_average(recalls, supports),
        "f1_weighted": weighted_average(f1s, supports),
        "kappa_weighting": kappa_weights,
        "kappa_score": cohen_kappa(pairs, numeric_labels, kappa_weights),
    }

    for label in numeric_labels:
        precision, recall, f1, support = per_label[label]
        metrics[f"class_{label}_precision"] = precision
        metrics[f"class_{label}_recall"] = recall
        metrics[f"class_{label}_f1"] = f1
        metrics[f"class_{label}_support"] = support

    return metrics


def write_results(output_path, results: list[dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for result in results:
        for key in result.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Per-modality LLM-judge metrics.")
    parser.add_argument("--input", type=Path, default=config.PREDICTIONS_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.EVAL_DIR,
        help="Directory for any modality without a canonical ROARS path (i.e. not written/spoken).",
    )
    parser.add_argument(
        "--dataset-name",
        default="combined",
        help="Prefix for generic (non-canonical) output filenames, matching export_workbook.py's "
        "<dataset>_llm_judge_metrics_detailed_<condition>.csv naming.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    rows = read_rows(input_path)
    if not rows:
        raise ValueError(f"No data rows found in {input_path}")

    run_pairs = find_run_pairs(rows[0].keys())
    if not run_pairs:
        raise ValueError("No matching llm_judge 2-class / 3-class run columns were found.")

    modality_counts = Counter(normalize_label(row.get(config.MODALITY_COLUMN, "")).lower() for row in rows)
    modality_counts.pop("", None)
    print(f"Loaded {len(rows)} rows from {input_path}")
    print(f"Modalities found: {dict(modality_counts)}")

    use_canonical = input_path == config.PREDICTIONS_PATH
    skipped: list[str] = []

    for modality in sorted(modality_counts):
        output_path = output_path_for_modality(modality, args.output_dir, use_canonical, args.dataset_name)
        results: list[dict[str, object]] = []
        for run_name, two_class_pred_column, three_class_pred_column in run_pairs:
            for task_name, gold_column, pred_column, labels, kappa_weights in (
                (
                    "2-class",
                    config.TWO_CLASS_GOLD_COLUMN,
                    two_class_pred_column,
                    ["0", "1"],
                    "linear",
                ),
                (
                    "3-class",
                    config.THREE_CLASS_GOLD_COLUMN,
                    three_class_pred_column,
                    ["0", "1", "2"],
                    "quadratic",
                ),
            ):
                metrics = compute_task_metrics(
                    rows=rows,
                    modality=modality,
                    run_name=run_name,
                    task_name=task_name,
                    gold_column=gold_column,
                    pred_column=pred_column,
                    labels=labels,
                    kappa_weights=kappa_weights,
                )
                if metrics is None:
                    skipped.append(f"modality={modality}, run={run_name}, task={task_name}")
                    continue
                results.append(metrics)

        if not results:
            print(f"Skipped modality={modality!r}: no scoreable rows for any run/task.")
            continue

        write_results(output_path, results)
        print(f"Saved detailed metrics for modality={modality!r} to: {output_path}")

    if skipped:
        print(f"\nSkipped {len(skipped)} modality/run/task combination(s) with no scoreable rows:")
        for entry in skipped:
            print(f"  {entry}")


if __name__ == "__main__":
    main()
