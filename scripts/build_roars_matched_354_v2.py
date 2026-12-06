#!/usr/bin/env python3
"""Build the corrected matched-354 v2 datasets without external source files.

V1 accidentally used the newer Qwen3-ASR transcript column.  V2 preserves the
five unaffected transcript conditions byte-for-byte and rebuilds only Qwen3-ASR
from the exact historical paper-run JSONL files, adding the canonical original-
blank responses needed to reach 714 training and 354 evaluation rows.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import build_roars_matched_354 as v1


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNAFFECTED_CONDITIONS = (
    "manual",
    "gpt4o_context",
    "gpt4o_no_prompt",
    "parakeet",
    "whisper",
)
EXPECTED_ROWS = {"train": 714, "eval": 354}
EXPECTED_HISTORICAL_QWEN_ROWS = {"train": 640, "eval": 341}


def response_text(row: dict[str, Any]) -> str:
    prefix, marker, response = str(row["user"]).rpartition(v1.RESPONSE_MARKER)
    if not marker or not prefix:
        raise ValueError("Row is missing the student-response marker")
    return response


def prompt_prefix(row: dict[str, Any]) -> str:
    prefix, marker, _ = str(row["user"]).rpartition(v1.RESPONSE_MARKER)
    if not marker or not prefix:
        raise ValueError("Row is missing the student-response marker")
    return prefix


def normalized_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return v1.canonical_key(row)


def read_required_rows(path: Path, expected: int) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required dataset: {path}")
    rows = v1.read_jsonl(path)
    if len(rows) != expected:
        raise ValueError(f"{path} has {len(rows)} rows; expected {expected}")
    keys = [normalized_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate response keys in {path}")
    return rows


def build_qwen_split(
    template_rows: list[dict[str, Any]],
    historical_rows: list[dict[str, Any]],
    split: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    historical_by_key = {normalized_key(row): row for row in historical_rows}
    expected_historical_keys = {
        normalized_key(row)
        for row in template_rows
        if row.get("transcript_status") != "original_blank"
    }
    historical_keys = set(historical_by_key)
    if historical_keys != expected_historical_keys:
        raise ValueError(
            f"Historical Qwen/{split} membership mismatch: "
            f"missing={len(expected_historical_keys - historical_keys)}, "
            f"unexpected={len(historical_keys - expected_historical_keys)}"
        )

    built: list[dict[str, Any]] = []
    statuses: Counter[str] = Counter()
    labels: Counter[int] = Counter()
    exact_historical_matches = 0
    for template in template_rows:
        key = normalized_key(template)
        target = int(template["target"])
        output = deepcopy(template)
        output["modality"] = "qwen3asr"

        if template.get("transcript_status") == "original_blank":
            transcript = ""
            status = "original_blank"
        else:
            historical = historical_by_key[key]
            historical_target = int(historical["target"])
            if historical_target != target:
                raise ValueError(
                    f"Target mismatch for {key}: template={target}, "
                    f"historical={historical_target}"
                )
            if str(historical["system"]) != str(output["system"]):
                raise ValueError(f"System instruction changed for {key}")
            if prompt_prefix(historical) != prompt_prefix(output):
                raise ValueError(f"Story/question prompt changed for {key}")
            transcript = response_text(historical)
            status = "asr_missing" if v1.is_blank(transcript) else "available"
            exact_historical_matches += 1

        output["user"] = v1.replace_response(str(output["user"]), transcript)
        output["transcript_status"] = status
        if response_text(output) != transcript:
            raise AssertionError(f"Transcript replacement failed for {key}")
        built.append(output)
        statuses[status] += 1
        labels[target] += 1

    if exact_historical_matches != EXPECTED_HISTORICAL_QWEN_ROWS[split]:
        raise AssertionError(
            f"Expected {EXPECTED_HISTORICAL_QWEN_ROWS[split]} exact historical "
            f"Qwen matches for {split}; found {exact_historical_matches}"
        )
    return built, {
        "rows": len(built),
        "label_counts": {str(label): labels[label] for label in sorted(labels)},
        "transcript_status_counts": dict(sorted(statuses.items())),
        "exact_historical_transcript_matches": exact_historical_matches,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--v1-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    v1_dir = (args.v1_dir or project_root / "data/roars_matched_354").resolve()
    output_dir = (
        args.output_dir or project_root / "data/roars_matched_354_v2"
    ).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty: {output_dir}")

    templates: dict[str, list[dict[str, Any]]] = {}
    historical: dict[str, list[dict[str, Any]]] = {}
    historical_paths = {
        "train": project_root / "data/roars/train_qwen3tts_qwen3asr.jsonl",
        "eval": project_root / "data/roars/eval_qwen3tts_qwen3asr.jsonl",
    }
    for split in ("train", "eval"):
        templates[split] = read_required_rows(
            v1_dir / f"{split}_manual.jsonl", EXPECTED_ROWS[split]
        )
        historical[split] = read_required_rows(
            historical_paths[split], EXPECTED_HISTORICAL_QWEN_ROWS[split]
        )

    qwen_outputs: dict[str, list[dict[str, Any]]] = {}
    qwen_audit: dict[str, Any] = {}
    for split in ("train", "eval"):
        qwen_outputs[split], qwen_audit[split] = build_qwen_split(
            templates[split], historical[split], split
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, Any] = {}
    for condition in UNAFFECTED_CONDITIONS:
        for split in ("train", "eval"):
            filename = f"{split}_{condition}.jsonl"
            source = v1_dir / filename
            read_required_rows(source, EXPECTED_ROWS[split])
            destination = output_dir / filename
            shutil.copyfile(source, destination)
            if v1.sha256(source) != v1.sha256(destination):
                raise AssertionError(f"Copied dataset changed bytes: {filename}")
            copied[filename] = {
                "source": str(source.relative_to(project_root)),
                "sha256": v1.sha256(destination),
                "byte_identical_to_v1": True,
            }

    for split, rows in qwen_outputs.items():
        write_jsonl(output_dir / f"{split}_qwen3asr.jsonl", rows)

    outputs = {}
    for path in sorted(output_dir.glob("*.jsonl")):
        split = path.name.split("_", 1)[0]
        outputs[path.name] = {
            "rows": EXPECTED_ROWS[split],
            "sha256": v1.sha256(path),
        }

    manifest = {
        "experiment": "paper_matched_354_v2",
        "purpose": "Correct v1 to use the exact historical paper-run Qwen3-ASR transcripts",
        "v1_dataset": {
            "path": str(v1_dir.relative_to(project_root)),
            "manifest_sha256": v1.sha256(v1_dir / "manifest.json"),
        },
        "correction": {
            "affected_condition": "qwen3asr",
            "rejected_v1_source": "Qwen3-ASR pretrained | new qwen3tts_xvec_full audio",
            "authoritative_sources": {
                split: {
                    "path": str(path.relative_to(project_root)),
                    "rows": EXPECTED_HISTORICAL_QWEN_ROWS[split],
                    "sha256": v1.sha256(path),
                }
                for split, path in historical_paths.items()
            },
            "original_blank_rows_added": {"train": 74, "eval": 13},
        },
        "unaffected_files": copied,
        "qwen3asr_audit": qwen_audit,
        "outputs": outputs,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote corrected matched datasets to {output_dir}")
    print("Preserved 10 unaffected JSONL files byte-for-byte from v1")
    for split in ("train", "eval"):
        audit = qwen_audit[split]
        print(
            f"qwen3asr/{split}: {audit['rows']} rows; "
            f"exact historical matches={audit['exact_historical_transcript_matches']}; "
            f"statuses={audit['transcript_status_counts']}"
        )


if __name__ == "__main__":
    main()
