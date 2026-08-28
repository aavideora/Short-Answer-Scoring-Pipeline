#!/usr/bin/env python3
"""
Compute human-human (inter-annotator) agreement for the celerai dataset's two
human annotators, using the same metric methodology as evaluate.py: sklearn's
precision/recall/F1 (macro + weighted) and Cohen's kappa (quadratic-weighted,
since the 0/1/2 scale is ordinal -- matching the 3-class task's weighting
elsewhere in the pipeline).

Rows are deduped to one per (student, question_num) first: human_annotator_1_score/
human_annotator_2_score are a property of the question, not of the modality/answer-
source, but convert_celerai.py repeats them across every modality row for a given
question -- comparing the raw rows would inflate n without changing the kappa value
itself, so dedup keeps n meaningful.

Dependencies:
    pip install pandas scikit-learn
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

from roars_pipeline.io import normalize_text, read_table, write_table

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "converted" / "celerai_roars_format.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "eval_combined" / "human_agreement.csv"

ANNOTATOR_1_COLUMN = "human_annotator_1_score"
ANNOTATOR_2_COLUMN = "human_annotator_2_score"
QUESTION_TYPE_COLUMN = "question_type"
DEDUPE_KEYS = ["student", "question_num"]
LABELS = ["0", "1", "2"]
NUMERIC_LABELS = [0, 1, 2]


def dedupe_to_question_level(df: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in DEDUPE_KEYS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for dedup: {missing}")
    return df.drop_duplicates(subset=DEDUPE_KEYS, keep="first")


def compute_group_metrics(df: pd.DataFrame, group_name: str) -> dict[str, object] | None:
    eval_df = df[[ANNOTATOR_1_COLUMN, ANNOTATOR_2_COLUMN]].copy()
    eval_df[ANNOTATOR_1_COLUMN] = eval_df[ANNOTATOR_1_COLUMN].map(normalize_text)
    eval_df[ANNOTATOR_2_COLUMN] = eval_df[ANNOTATOR_2_COLUMN].map(normalize_text)
    eval_df = eval_df[
        eval_df[ANNOTATOR_1_COLUMN].isin(LABELS) & eval_df[ANNOTATOR_2_COLUMN].isin(LABELS)
    ]
    if eval_df.empty:
        return None

    annotator_1 = eval_df[ANNOTATOR_1_COLUMN].astype(int)
    annotator_2 = eval_df[ANNOTATOR_2_COLUMN].astype(int)

    return {
        "group": group_name,
        "n": len(eval_df),
        "precision_macro": precision_score(
            annotator_1, annotator_2, labels=NUMERIC_LABELS, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            annotator_1, annotator_2, labels=NUMERIC_LABELS, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            annotator_1, annotator_2, labels=NUMERIC_LABELS, average="macro", zero_division=0
        ),
        "precision_weighted": precision_score(
            annotator_1, annotator_2, labels=NUMERIC_LABELS, average="weighted", zero_division=0
        ),
        "recall_weighted": recall_score(
            annotator_1, annotator_2, labels=NUMERIC_LABELS, average="weighted", zero_division=0
        ),
        "f1_weighted": f1_score(
            annotator_1, annotator_2, labels=NUMERIC_LABELS, average="weighted", zero_division=0
        ),
        "cohen_kappa": cohen_kappa_score(annotator_1, annotator_2),
        "quadratic_weighted_kappa": cohen_kappa_score(annotator_1, annotator_2, weights="quadratic"),
        "percent_agreement": float((annotator_1 == annotator_2).mean()),
    }


def build_results(df: pd.DataFrame) -> list[dict[str, object]]:
    required_columns = [ANNOTATOR_1_COLUMN, ANNOTATOR_2_COLUMN, *DEDUPE_KEYS]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    deduped = dedupe_to_question_level(df)

    results: list[dict[str, object]] = []
    overall = compute_group_metrics(deduped, "Overall")
    if overall is not None:
        results.append(overall)

    if QUESTION_TYPE_COLUMN in deduped.columns:
        group_key = deduped[QUESTION_TYPE_COLUMN].map(normalize_text).str.lower()
        for qtype_key in sorted(group_key.unique()):
            if not qtype_key:
                continue
            group_metrics = compute_group_metrics(deduped[group_key == qtype_key], qtype_key.title())
            if group_metrics is not None:
                results.append(group_metrics)

    if not results:
        raise ValueError("No rows with valid scores from both annotators were found.")

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute human-human (inter-annotator) agreement.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = read_table(args.input)
    print(f"Loaded {len(df)} rows from {args.input}")

    results = build_results(df)
    results_df = pd.DataFrame(results)
    write_table(results_df, args.output)

    print("\nHuman-human agreement summary")
    for result in results:
        print(
            f"{result['group']}: n={result['n']}, "
            f"f1_macro={result['f1_macro']:.4f}, "
            f"quadratic_weighted_kappa={result['quadratic_weighted_kappa']:.4f}, "
            f"percent_agreement={result['percent_agreement']:.4f}"
        )

    print(f"\nSaved metrics to: {args.output}")


if __name__ == "__main__":
    main()
