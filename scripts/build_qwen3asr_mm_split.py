#!/usr/bin/env python3
"""Build the Qwen3-ASR multimodal JSONL split from the comparison CSV.

The existing qwen3tts_qwen3asr JSONL files define row membership and order.
The comparison CSV supplies the replacement transcript for the same qwen3tts
version-0 audio rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


SOURCE_MODALITY = "qwen3tts_qwen3asr"
OUTPUT_MODALITY = "qwen3tts_qwen3asr_mm"
TRANSCRIPT_COLUMN = "Qwen3-ASR mm | new qwen3tts_xvec_full audio"
KEY_FIELDS = ("student", "story", "question_num")
REQUIRED_CSV_COLUMNS = {
    *KEY_FIELDS,
    "tts_model",
    "version",
    "student_answer",
    TRANSCRIPT_COLUMN,
}


def normalize_words(text: str) -> list[str]:
    """Apply the normalization used for comparable ASR WER metadata."""
    text = text.lower().replace("’", "'")
    substitutions = {
        r"\b(cause|cuz|cos)\b": "because",
        r"\b(can't|cannot)\b": "can not",
        r"\bcouldn't\b": "could not",
        r"\bdidn't\b": "did not",
        r"\bdoesn't\b": "does not",
        r"\bdon't\b": "do not",
        r"\bwasn't\b": "was not",
        r"\bweren't\b": "were not",
        r"\bwouldn't\b": "would not",
        r"\bshouldn't\b": "should not",
        r"\bwon't\b": "will not",
        r"\bisn't\b": "is not",
        r"\baren't\b": "are not",
        r"\bhasn't\b": "has not",
        r"\bhaven't\b": "have not",
        r"\bhadn't\b": "had not",
        r"\bi'm\b": "i am",
        r"\bit's\b": "it is",
        r"\bthat's\b": "that is",
        r"\bthey're\b": "they are",
        r"\bthere's\b": "there is",
        r"\bwe're\b": "we are",
        r"\byou're\b": "you are",
        r"\b(um+|uh+|hmm+|mm+)\b": "",
    }
    for pattern, replacement in substitutions.items():
        text = re.sub(pattern, replacement, text)
    return re.findall(r"\b\w+\b", text)


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, reference_word in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_word in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (reference_word != hypothesis_word),
                )
            )
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    reference_words = normalize_words(reference)
    hypothesis_words = normalize_words(hypothesis)
    if not reference_words:
        return 0.0 if not hypothesis_words else float(len(hypothesis_words))
    return edit_distance(reference_words, hypothesis_words) / len(reference_words)


def load_csv_rows(csv_path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing_columns = REQUIRED_CSV_COLUMNS.difference(reader.fieldnames or [])
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required CSV columns: {missing}")
        selected = [
            row
            for row in reader
            if row["tts_model"] == "qwen3tts"
            and row["version"] == "0"
            and row[TRANSCRIPT_COLUMN].strip()
        ]

    indexed: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in selected:
        key = (row["student"], row["story"], row["question_num"])
        if key in indexed:
            raise ValueError(f"Duplicate selected CSV row: {key}")
        indexed[key] = row
    return indexed


def load_jsonl_keys(path: Path) -> list[tuple[str, str, str]]:
    keys = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                example = json.loads(line)
                keys.append(tuple(example[field] for field in KEY_FIELDS))
            except (json.JSONDecodeError, KeyError) as error:
                raise ValueError(f"Invalid source row at {path}:{line_number}: {error}") from error
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate student/story/question key in {path}")
    return keys


def validate_source_splits(project_root: Path, csv_rows: dict) -> tuple[int, int]:
    canonical: dict[str, list[tuple[str, str, str]]] = {}
    for split in ("train", "eval"):
        source = project_root / "data" / "roars" / f"{split}_{SOURCE_MODALITY}.jsonl"
        canonical[split] = load_jsonl_keys(source)

    train_keys = set(canonical["train"])
    eval_keys = set(canonical["eval"])
    overlap = train_keys.intersection(eval_keys)
    if overlap:
        raise ValueError(f"Source train/eval overlap contains {len(overlap)} rows")

    expected_keys = train_keys.union(eval_keys)
    csv_keys = set(csv_rows)
    if expected_keys != csv_keys:
        missing = expected_keys.difference(csv_keys)
        unexpected = csv_keys.difference(expected_keys)
        raise ValueError(
            "CSV/source row mismatch: "
            f"{len(missing)} source rows missing from CSV; "
            f"{len(unexpected)} unexpected selected CSV rows"
        )

    for split in ("train", "eval"):
        v2_source = project_root / "data" / "roars_v2" / f"{split}_{SOURCE_MODALITY}.jsonl"
        if load_jsonl_keys(v2_source) != canonical[split]:
            raise ValueError(f"roars_v2 {split} membership or ordering differs from roars")

    return len(train_keys), len(eval_keys)


def convert_file(source: Path, destination: Path, csv_rows: dict) -> int:
    converted = []
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            example = json.loads(line)
            key = (example["student"], example["story"], example["question_num"])
            if key not in csv_rows:
                raise ValueError(f"No matching CSV row for {source}: {key}")
            csv_row = csv_rows[key]
            transcript = csv_row[TRANSCRIPT_COLUMN].strip()
            prefix, separator, _ = example["user"].rpartition("Student response: ")
            if not separator:
                raise ValueError(f"Missing student-response marker in {source}: {key}")

            example["modality"] = OUTPUT_MODALITY
            example["wer"] = word_error_rate(csv_row["student_answer"], transcript)
            example["user"] = f"{prefix}{separator}{transcript}"
            converted.append(example)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for example in converted:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
    return len(converted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    csv_rows = load_csv_rows(args.csv_path)
    train_count, eval_count = validate_source_splits(args.project_root, csv_rows)
    print(
        f"Validated {train_count} train and {eval_count} eval rows; "
        "source/CSV membership matches exactly and train/eval overlap is zero"
    )
    total = 0
    for dataset_dir in ("roars", "roars_v2"):
        for split in ("train", "eval"):
            source = args.project_root / "data" / dataset_dir / f"{split}_{SOURCE_MODALITY}.jsonl"
            destination = args.project_root / "data" / dataset_dir / f"{split}_{OUTPUT_MODALITY}.jsonl"
            count = convert_file(source, destination, csv_rows)
            total += count
            print(f"Wrote {count} rows to {destination}")
    print(f"Wrote {total} rows across all output files")


if __name__ == "__main__":
    main()
