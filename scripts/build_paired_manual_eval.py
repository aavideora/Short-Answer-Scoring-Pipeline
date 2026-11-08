#!/usr/bin/env python3
"""Create the manual evaluation subset paired to the Qwen3-ASR MM rows."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "data/roars_v2/eval_original.jsonl"
ASR = ROOT / "data/roars_v2/eval_qwen3tts_qwen3asr_mm.jsonl"
OUTPUT = ROOT / "data/roars_v2/eval_original_qwen3asr_mm_paired.jsonl"


def canonical_group(value: object) -> str:
    return re.sub(r"\|\|(\d+)\.0\|\|", r"||\1||", str(value))


def row_key(row: dict) -> tuple[str, str]:
    return str(row["student"]), canonical_group(row["group_key"])


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    manual_rows = read_jsonl(MANUAL)
    asr_rows = read_jsonl(ASR)
    manual_by_key = {row_key(row): row for row in manual_rows}
    if len(manual_by_key) != len(manual_rows):
        raise ValueError("Manual evaluation rows do not have unique student/question keys")

    paired = []
    for asr_row in asr_rows:
        key = row_key(asr_row)
        if key not in manual_by_key:
            raise ValueError(f"Missing manual counterpart for {key}")
        manual_row = manual_by_key[key]
        if int(manual_row["target"]) != int(asr_row["target"]):
            raise ValueError(f"Target mismatch for {key}")
        paired.append(manual_row)

    with OUTPUT.open("w", encoding="utf-8") as handle:
        for row in paired:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(paired)} paired manual rows to {OUTPUT}")


if __name__ == "__main__":
    main()
