#!/usr/bin/env python3
"""
Evaluate LLM-as-a-judge outputs after filtering by modality.

This script reads `ROARS_llm_judged.csv`, computes the same summary metrics
used in the existing evaluation flow, and writes one output file for each
modality:

- `ROARS_llm_judge_metrics_written.csv`
- `ROARS_llm_judge_metrics_spoken.csv`
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Iterable


INPUT_FILE_PATH = Path("ROARS_llm_judged.csv")
MODALITY_COLUMN = "modality"
STUDENT_ANSWER_COLUMN = "student_answer"
TWO_CLASS_GOLD_COLUMN = "2class_human_groundtruth"
THREE_CLASS_GOLD_COLUMN = "3class_human_groundtruth"

OUTPUT_FILES = {
    "written": Path("ROARS_llm_judge_metrics_written.csv"),
    "spoken": Path("ROARS_llm_judge_metrics_spoken.csv"),
}


def normalize_label(value: str | None) -> str:
    if value is None:
        return ""
    return value.strip()


def read_rows(input_path: Path) -> list[dict[str, str]]:
    with input_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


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
        if normalize_label(row.get(MODALITY_COLUMN, "")).lower() != modality:
            continue

        student_answer = normalize_label(row.get(STUDENT_ANSWER_COLUMN, ""))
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
) -> dict[str, object]:
    pairs = filter_eval_rows(rows, modality, gold_column, pred_column, labels)
    if not pairs:
        raise ValueError(f"No valid rows available for modality={modality}, run={run_name}, task={task_name}.")

    numeric_labels = [int(label) for label in labels]
    per_label = [precision_recall_f1_for_label(pairs, label) for label in numeric_labels]

    precisions = [metric[0] for metric in per_label]
    recalls = [metric[1] for metric in per_label]
    f1s = [metric[2] for metric in per_label]
    supports = [metric[3] for metric in per_label]

    return {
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


def write_results(output_path: Path, results: list[dict[str, object]]) -> None:
    fieldnames = [
        "modality",
        "run_name",
        "task",
        "gold_column",
        "prediction_column",
        "n_scored_rows",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "kappa_weighting",
        "kappa_score",
    ]
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def main() -> None:
    if not INPUT_FILE_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE_PATH}")

    rows = read_rows(INPUT_FILE_PATH)
    if not rows:
        raise ValueError(f"No data rows found in {INPUT_FILE_PATH}")

    run_pairs = find_run_pairs(rows[0].keys())
    if not run_pairs:
        raise ValueError("No matching llm_judge 2-class / 3-class run columns were found.")

    modality_counts = Counter(normalize_label(row.get(MODALITY_COLUMN, "")).lower() for row in rows)
    print(f"Loaded {len(rows)} rows from {INPUT_FILE_PATH}")
    print(f"Modalities found: {dict(modality_counts)}")

    for modality, output_path in OUTPUT_FILES.items():
        results: list[dict[str, object]] = []
        for run_name, two_class_pred_column, three_class_pred_column in run_pairs:
            results.append(
                compute_task_metrics(
                    rows=rows,
                    modality=modality,
                    run_name=run_name,
                    task_name="2-class",
                    gold_column=TWO_CLASS_GOLD_COLUMN,
                    pred_column=two_class_pred_column,
                    labels=["0", "1"],
                    kappa_weights="linear",
                )
            )
            results.append(
                compute_task_metrics(
                    rows=rows,
                    modality=modality,
                    run_name=run_name,
                    task_name="3-class",
                    gold_column=THREE_CLASS_GOLD_COLUMN,
                    pred_column=three_class_pred_column,
                    labels=["0", "1", "2"],
                    kappa_weights="quadratic",
                )
            )

        write_results(output_path, results)

        print(f"\n{modality} evaluation summary")
        for result in results:
            print(
                f"{result['run_name']} | {result['task']}: "
                f"n={result['n_scored_rows']}, "
                f"precision_macro={float(result['precision_macro']):.4f}, "
                f"recall_macro={float(result['recall_macro']):.4f}, "
                f"f1_macro={float(result['f1_macro']):.4f}, "
                f"{result['kappa_weighting']}_weighted_kappa={float(result['kappa_score']):.4f}"
            )
        print(f"Saved metrics to: {output_path}")


if __name__ == "__main__":
    main()
