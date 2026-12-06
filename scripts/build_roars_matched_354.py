#!/usr/bin/env python3
"""Build matched 714/354 ROARS transcript datasets from the ASR master workbook."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import openpyxl


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHEET_NAME = "Qwen3TTS_Xvec_Compare_20261105_"
TTS_MODEL = "qwen3tts"
TTS_VERSION = 0
RESPONSE_MARKER = "Student response: "

CONDITIONS = {
    "manual": "student_answer",
    "gpt4o_context": "GPT-4o Transcribe Context | gpt4o_context__20260915_032700",
    "gpt4o_no_prompt": "GPT-4o Transcribe No Prompt | gpt4o_no_prompt__20260915_034500",
    "parakeet": "asr_parakeet_ft",
    "qwen3asr": "Qwen3-ASR pretrained | new qwen3tts_xvec_full audio",
    "whisper": "Whisper Large V3 | whisper_large_v3__20260915_131950",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_blank(value: Any) -> bool:
    return value is None or not str(value).strip()


def normalize_story(value: Any) -> str:
    match = re.search(r"(\d+)(?:\.0)?$", str(value).strip())
    if not match:
        raise ValueError(f"Could not identify story number from {value!r}")
    return match.group(1)


def normalize_question(value: Any) -> str:
    text = str(value).strip()
    match = re.fullmatch(r"(?:Q)?(\d+)(?:\.0)?", text, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Could not identify question number from {value!r}")
    return f"Q{match.group(1)}"


def row_key(student: Any, story: Any, question: Any) -> tuple[str, str, str]:
    return str(student).strip(), normalize_story(story), normalize_question(question)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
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


def canonical_key(row: dict[str, Any]) -> tuple[str, str, str]:
    story = row.get("story_title", row.get("story"))
    return row_key(row["student"], story, row["question_num"])


def load_canonical_splits(project_root: Path) -> dict[str, list[dict[str, Any]]]:
    paths = {
        "train": project_root / "data/roars/train.jsonl",
        "eval": project_root / "data/roars/eval_original.jsonl",
    }
    splits = {name: read_jsonl(path) for name, path in paths.items()}
    expected_sizes = {"train": 714, "eval": 354}
    all_keys: set[tuple[str, str, str]] = set()
    for split, rows in splits.items():
        if len(rows) != expected_sizes[split]:
            raise ValueError(
                f"Canonical {split} split has {len(rows)} rows; expected {expected_sizes[split]}"
            )
        keys = [canonical_key(row) for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Canonical {split} split contains duplicate row keys")
        overlap = all_keys.intersection(keys)
        if overlap:
            raise ValueError(f"Canonical train/eval overlap contains {len(overlap)} rows")
        all_keys.update(keys)
    return splits


def workbook_value(row: tuple[Any, ...], index: dict[str, int], column: str) -> Any:
    position = index[column]
    return row[position] if position < len(row) else None


def version_is_zero(value: Any) -> bool:
    try:
        return float(value) == float(TTS_VERSION)
    except (TypeError, ValueError):
        return False


def load_workbook_rows(workbook_path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    workbook = openpyxl.load_workbook(workbook_path, read_only=True, data_only=True)
    if SHEET_NAME not in workbook.sheetnames:
        raise ValueError(f"Workbook does not contain required sheet {SHEET_NAME!r}")
    worksheet = workbook[SHEET_NAME]
    iterator = worksheet.iter_rows(values_only=True)
    headers = [str(value or "").strip() for value in next(iterator)]
    index = {header: position for position, header in enumerate(headers)}
    required = {
        "student",
        "story",
        "question_num",
        "tts_model",
        "version",
        "3class_human_groundtruth",
        *CONDITIONS.values(),
    }
    missing = required.difference(index)
    if missing:
        raise ValueError(f"Workbook is missing columns: {', '.join(sorted(missing))}")

    selected: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in iterator:
        if str(workbook_value(row, index, "tts_model") or "").strip() != TTS_MODEL:
            continue
        if not version_is_zero(workbook_value(row, index, "version")):
            continue
        key = row_key(
            workbook_value(row, index, "student"),
            workbook_value(row, index, "story"),
            workbook_value(row, index, "question_num"),
        )
        if key in selected:
            raise ValueError(f"Duplicate selected workbook row: {key}")
        selected[key] = {
            "target": int(workbook_value(row, index, "3class_human_groundtruth")),
            "transcripts": {
                condition: workbook_value(row, index, column)
                for condition, column in CONDITIONS.items()
            },
        }
    return selected


def replace_response(user_prompt: str, transcript: str) -> str:
    prefix, marker, _ = user_prompt.rpartition(RESPONSE_MARKER)
    if not marker:
        raise ValueError("Canonical prompt is missing the student-response marker")
    return f"{prefix}{marker}{transcript}"


def build_outputs(
    splits: dict[str, list[dict[str, Any]]],
    workbook_rows: dict[tuple[str, str, str], dict[str, Any]],
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[str, Any]]:
    canonical_keys = {
        canonical_key(row) for rows in splits.values() for row in rows
    }
    workbook_keys = set(workbook_rows)
    if canonical_keys != workbook_keys:
        raise ValueError(
            "Workbook/canonical membership mismatch: "
            f"{len(canonical_keys - workbook_keys)} canonical rows missing; "
            f"{len(workbook_keys - canonical_keys)} unexpected workbook rows"
        )

    outputs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    audit: dict[str, Any] = {}
    for condition in CONDITIONS:
        condition_audit: dict[str, Any] = {}
        for split, canonical_rows in splits.items():
            built_rows: list[dict[str, Any]] = []
            statuses: Counter[str] = Counter()
            labels: Counter[int] = Counter()
            for canonical_row in canonical_rows:
                key = canonical_key(canonical_row)
                source = workbook_rows[key]
                target = int(canonical_row["target"])
                if target != source["target"]:
                    raise ValueError(
                        f"Target mismatch for {key}: canonical={target}, workbook={source['target']}"
                    )
                manual_value = source["transcripts"]["manual"]
                transcript_value = source["transcripts"][condition]
                if is_blank(manual_value):
                    status = "original_blank"
                    transcript = ""
                elif is_blank(transcript_value):
                    status = "asr_missing"
                    transcript = ""
                else:
                    status = "available"
                    transcript = str(transcript_value).strip()

                output_row = deepcopy(canonical_row)
                output_row["modality"] = condition
                output_row["user"] = replace_response(str(output_row["user"]), transcript)
                output_row["transcript_status"] = status
                built_rows.append(output_row)
                statuses[status] += 1
                labels[target] += 1
            outputs[(split, condition)] = built_rows
            condition_audit[split] = {
                "rows": len(built_rows),
                "label_counts": {str(label): labels[label] for label in sorted(labels)},
                "transcript_status_counts": dict(sorted(statuses.items())),
            }
        audit[condition] = condition_audit
    return outputs, audit


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Path to Synthetic_ROARS_ASR_Master.xlsx")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    workbook_path = args.workbook.resolve()
    output_dir = (args.output_dir or project_root / "data/roars_matched_354").resolve()
    if not workbook_path.is_file():
        raise SystemExit(f"Workbook not found: {workbook_path}")
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output directory is not empty: {output_dir}")

    splits = load_canonical_splits(project_root)
    workbook_rows = load_workbook_rows(workbook_path)
    outputs, audit = build_outputs(splits, workbook_rows)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Any] = {}
    for (split, condition), rows in sorted(outputs.items()):
        path = output_dir / f"{split}_{condition}.jsonl"
        write_jsonl(path, rows)
        written[path.name] = {"rows": len(rows), "sha256": sha256(path)}

    canonical_paths = {
        "train": project_root / "data/roars/train.jsonl",
        "eval": project_root / "data/roars/eval_original.jsonl",
    }
    manifest = {
        "experiment": "paper_matched_354_v1",
        "source_workbook": {
            "filename": workbook_path.name,
            "sha256": sha256(workbook_path),
            "sheet": SHEET_NAME,
            "filter": {"tts_model": TTS_MODEL, "version": TTS_VERSION},
        },
        "canonical_split_membership": {
            split: {
                "path": str(path.relative_to(project_root)),
                "rows": len(splits[split]),
                "sha256": sha256(path),
            }
            for split, path in canonical_paths.items()
        },
        "condition_source_columns": CONDITIONS,
        "audit": audit,
        "outputs": written,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Validated {len(workbook_rows)} matched workbook rows")
    print(f"Wrote {len(written)} datasets and {manifest_path}")
    for condition, condition_audit in audit.items():
        train_missing = condition_audit["train"]["transcript_status_counts"].get("asr_missing", 0)
        eval_missing = condition_audit["eval"]["transcript_status_counts"].get("asr_missing", 0)
        print(
            f"{condition}: 714 train, 354 eval; "
            f"ASR-missing nonblank responses train={train_missing}, eval={eval_missing}"
        )


if __name__ == "__main__":
    main()
