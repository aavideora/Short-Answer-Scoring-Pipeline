#!/usr/bin/env python3
"""
Evaluate LLM-as-a-judge outputs against human ground-truth labels with detailed metrics.

Dependencies:
    pip install pandas scikit-learn openpyxl
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


# ----------------------------
# Configuration
# ----------------------------
INPUT_FILE_PATH = "ROARS_llm_judged.csv"
OUTPUT_FILE_PATH = "eval/ROARS_llm_judge_metrics_detailed.csv"
STUDENT_ANSWER_COLUMN = "student_answer"

TWO_CLASS_GOLD_COLUMN = "2class_human_groundtruth"
THREE_CLASS_GOLD_COLUMN = "3class_human_groundtruth"


def read_table(input_path: Path) -> pd.DataFrame:
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path, encoding="utf-8-sig")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(input_path)
    raise ValueError(f"Unsupported input format: {input_path.suffix}")


def write_table(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        return
    if suffix in {".xlsx", ".xls"}:
        df.to_excel(output_path, index=False)
        return
    raise ValueError(f"Unsupported output format: {output_path.suffix}")


def normalize_label(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def find_run_pairs(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    run_pairs: list[tuple[str, str, str]] = []

    two_class_runs = {
        column[len("llm_judge_2class_") :]: column
        for column in df.columns
        if column.startswith("llm_judge_2class_")
    }
    three_class_runs = {
        column[len("llm_judge_3class_") :]: column
        for column in df.columns
        if column.startswith("llm_judge_3class_")
    }

    for run_name in sorted(set(two_class_runs) & set(three_class_runs)):
        run_pairs.append((run_name, two_class_runs[run_name], three_class_runs[run_name]))

    if "llm_judge_2class" in df.columns and "llm_judge_3class" in df.columns:
        run_pairs.append(("default", "llm_judge_2class", "llm_judge_3class"))

    return run_pairs


def prepare_eval_frame(
    df: pd.DataFrame,
    gold_column: str,
    pred_column: str,
    allowed_labels: list[str],
) -> pd.DataFrame:
    required_columns = [STUDENT_ANSWER_COLUMN, gold_column, pred_column]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    eval_df = df[required_columns].copy()
    eval_df[STUDENT_ANSWER_COLUMN] = eval_df[STUDENT_ANSWER_COLUMN].map(normalize_label)
    eval_df[gold_column] = eval_df[gold_column].map(normalize_label)
    eval_df[pred_column] = eval_df[pred_column].map(normalize_label)

    eval_df = eval_df[
        (eval_df[STUDENT_ANSWER_COLUMN] != "")
        & eval_df[gold_column].isin(allowed_labels)
        & eval_df[pred_column].isin(allowed_labels)
    ].copy()

    return eval_df


def confusion_matrix_as_json(y_true: pd.Series, y_pred: pd.Series, numeric_labels: list[int]) -> str:
    matrix = confusion_matrix(y_true, y_pred, labels=numeric_labels)
    return json.dumps({"labels": numeric_labels, "matrix": matrix.tolist()})


def per_class_metrics(y_true: pd.Series, y_pred: pd.Series, numeric_labels: list[int]) -> dict[str, float]:
    _, _, f1s, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=numeric_labels,
        average=None,
        zero_division=0,
    )

    metrics: dict[str, float] = {}
    for index, label in enumerate(numeric_labels):
        metrics[f"class_{label}_f1"] = f1s[index]
    return metrics


def compute_task_metrics(
    df: pd.DataFrame,
    run_name: str,
    task_name: str,
    gold_column: str,
    pred_column: str,
    labels: list[str],
    kappa_weights: str,
) -> dict[str, object]:
    eval_df = prepare_eval_frame(df, gold_column, pred_column, labels)

    if eval_df.empty:
        raise ValueError(f"No valid rows available for run={run_name}, task={task_name}.")

    y_true = eval_df[gold_column].astype(int)
    y_pred = eval_df[pred_column].astype(int)
    numeric_labels = [int(label) for label in labels]

    metrics: dict[str, object] = {
        "run_name": run_name,
        "task": task_name,
        "n_scored_rows": len(eval_df),
        "f1_macro": f1_score(
            y_true, y_pred, labels=numeric_labels, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            y_true, y_pred, labels=numeric_labels, average="weighted", zero_division=0
        ),
        "kappa_score": cohen_kappa_score(y_true, y_pred, weights=kappa_weights),
        "confusion_matrix": confusion_matrix_as_json(y_true, y_pred, numeric_labels),
    }
    metrics.update(per_class_metrics(y_true, y_pred, numeric_labels))
    return metrics


def main() -> None:
    input_path = Path(INPUT_FILE_PATH)
    output_path = Path(OUTPUT_FILE_PATH)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = read_table(input_path)
    print(f"Loaded {len(df)} rows from {input_path}")

    run_pairs = find_run_pairs(df)
    if not run_pairs:
        raise ValueError("No matching llm_judge 2-class / 3-class run columns were found.")

    results: list[dict[str, object]] = []
    for run_name, two_class_pred_column, three_class_pred_column in run_pairs:
        results.append(
            compute_task_metrics(
                df=df,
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
                df=df,
                run_name=run_name,
                task_name="3-class",
                gold_column=THREE_CLASS_GOLD_COLUMN,
                pred_column=three_class_pred_column,
                labels=["0", "1", "2"],
                kappa_weights="quadratic",
            )
        )

    results_df = pd.DataFrame(results)
    write_table(results_df, output_path)

    print("\nEvaluation summary")
    for result in results:
        print(
            f"{result['run_name']} | {result['task']}: "
            f"n={result['n_scored_rows']}, "
            f"f1_macro={result['f1_macro']:.4f}, "
            f"kappa={result['kappa_score']:.4f}"
        )

    print(f"\nSaved metrics to: {output_path}")


if __name__ == "__main__":
    main()
