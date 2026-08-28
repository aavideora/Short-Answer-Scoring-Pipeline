#!/usr/bin/env python3
"""
Convert the CELERAI answer-scoring workbook into the ROARS scoring schema.

Reads two tabs from the raw workbook:
  - LLM_Fixed_Transcript: story text, question text, and one column per
    "answer source" (the manual transcript plus every ASR/LLM transcription
    run). Each answer-source column becomes a `modality` value, mirroring how
    ROARS uses `modality` to distinguish written vs. spoken answers.
  - Human_Annotations_AnswerScoring: two human annotators' 0/1/2 scores for
    the manually transcribed answer to each question.

The two tabs are joined on (file id, story title, repeat #, question text).
Rows that fail to join cleanly (no match, or an ambiguous multi-row match) are
never silently dropped or guessed at -- they're written to the report
workbook instead, with the reason and the source row number, for manual
follow-up.

The converted rows are then merged with ROARS.csv into a single final sheet
(a `dataset_source` column marks each row's origin, since e.g. `modality`
means written/spoken in ROARS but the ASR/transcript source in the celerai
data). Pass --no-merge to skip this and only write the celerai-only sheet.

Dependencies:
    pip install pandas openpyxl
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional

import openpyxl
import pandas as pd

from roars_pipeline import config
from roars_pipeline.combine_datasets import load_dataset
from roars_pipeline.io import write_table

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "unformatted_celerai_data.xlsx"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "converted" / "celerai_roars_format.csv"
DEFAULT_REPORT = PROJECT_ROOT / "outputs" / "converted" / "celerai_conversion_report.xlsx"
DEFAULT_FINAL_OUTPUT = PROJECT_ROOT / "outputs" / "converted" / "roars_and_celerai_combined.csv"
DEFAULT_CELERAI_SOURCE_NAME = "celerai"
DEFAULT_ROARS_SOURCE_NAME = "roars"

LLM_SHEET = "LLM_Fixed_Transcript"
SCORING_SHEET = "Human_Annotations_AnswerScoring"

# LLM_Fixed_Transcript column layout (0-indexed):
# 0 File id | 1 Story title | 2 Full Story | 3 Type | 4 Repeat # |
# 5 Question start time (Ignore) | 6 Question end time (Ignore) |
# 7 Question text | 8 Start time (s) | 9 end time (s) | 10 Tanscription *
LLM_FIXED_COLS = 11
METRIC_SUFFIXES = {"avg_logprob", "words", "wer", "tokens", "ins_rate", "del_rate", "sub_rate"}
RUN_TS_RE = re.compile(r"__(\d{8}_\d{6})$")
START_TIME_TOLERANCE_SECONDS = 2


def last_data_row(ws) -> int:
    last = 0
    for i, row in enumerate(ws.iter_rows(values_only=True), start=1):
        if any(v is not None and str(v).strip() != "" for v in row):
            last = i
    return last


def norm_fid(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "file id":
        return None
    if "." in text:
        text = text.rsplit(".", 1)[0]
    return text.lower()


def norm_text(value: object) -> Optional[str]:
    if value is None:
        return None
    text = " ".join(str(value).strip().split())
    return text or None


def clean(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def norm_score(value: object) -> Optional[int]:
    """The two annotator score columns mix real ints with text-formatted
    numbers (e.g. '1' as a string) in the raw sheet -- normalize both to
    int so equality comparisons aren't fooled by type mismatches."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def norm_clock_seconds(value: object) -> Optional[float]:
    """Normalize a start/end-time cell (Excel time, 'M:SS' string, or raw
    seconds) to a seconds-elapsed float. Sheet times are stored as h:mm
    Excel time values where the entered minutes land in .hour and the
    entered seconds land in .minute (e.g. "3:11" -> time(3, 11))."""
    if value is None:
        return None
    if hasattr(value, "hour") and hasattr(value, "minute"):
        return value.hour * 60 + value.minute
    text = str(value).strip()
    if text in ("", "-", "N/A"):
        return None
    if ":" in text:
        parts = text.split(":")
        try:
            parts = [int(p) for p in parts]
        except ValueError:
            return None
        if len(parts) == 2:
            return float(parts[0] * 60 + parts[1])
        if len(parts) == 3:
            return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
        return None
    try:
        return float(text)
    except ValueError:
        return None


def build_answer_columns(row0: tuple, row1: tuple) -> list[tuple[int, str]]:
    """Return (column_index, modality_label) for every answer-text column
    in LLM_Fixed_Transcript, to the right of the fixed columns. Handles:
      - merged multi-column ASR metric blocks (pred_text + wer/etc.), where
        only pred_text carries answer text and the block's merged header
        (forward-filled) becomes the modality label.
      - single "RUN: ..." columns, where the row-1 label is already a
        human-readable modality name; duplicated names (the same transcribe
        strategy re-run at a different timestamp) are disambiguated with the
        run's timestamp suffix.
    """
    filled_block = list(row0)
    last = None
    for i, value in enumerate(filled_block):
        if value is not None:
            last = value
        filled_block[i] = last

    seen: dict[str, int] = {}
    columns: list[tuple[int, str]] = []
    for idx in range(LLM_FIXED_COLS, len(row1)):
        label1 = row1[idx]
        if label1 is None:
            continue
        block_label = filled_block[idx]
        if label1 == "pred_text":
            modality = block_label
        elif label1 in METRIC_SUFFIXES:
            continue
        else:
            modality = label1

        if modality in seen:
            seen[modality] += 1
            match = RUN_TS_RE.search(str(block_label) or "")
            suffix = match.group(1) if match else block_label
            modality = f"{modality} [{suffix}]"
        else:
            seen[modality] = 1
        columns.append((idx, modality))
    return columns


def load_llm_rows(ws, answer_columns: list[tuple[int, str]]) -> tuple[dict, list[dict]]:
    """Returns (rows_by_key, skipped_malformed)."""
    rows_by_key: dict[tuple, list[dict]] = {}
    skipped: list[dict] = []

    last_row = last_data_row(ws)
    for row_number, row in enumerate(ws.iter_rows(min_row=3, max_row=last_row, values_only=True), start=3):
        file_id_raw = row[0]
        if file_id_raw is None:
            continue
        fid = norm_fid(file_id_raw)
        if fid is None:
            continue

        qtype = clean(row[3])
        if qtype.lower() == "connection":
            continue

        question_text = norm_text(row[7])
        if question_text is None:
            skipped.append(
                {
                    "sheet": LLM_SHEET,
                    "row_number": row_number,
                    "file_id": file_id_raw,
                    "reason": "missing question text",
                }
            )
            continue

        repeat = row[4]
        key = (fid, norm_text(row[1]), repeat, question_text)
        entry = {
            "row_number": row_number,
            "file_id": file_id_raw,
            "story_title": row[1],
            "story_text": row[2],
            "question_type": qtype,
            "repeat": repeat,
            "answer_start_time": row[8],
            "question_text": row[7],
            "manual_transcript": row[10],
            "answers": {modality: row[idx] for idx, modality in answer_columns},
        }
        rows_by_key.setdefault(key, []).append(entry)

    return rows_by_key, skipped


def load_scoring_rows(ws) -> tuple[dict, list[dict]]:
    rows_by_key: dict[tuple, list[dict]] = {}
    skipped: list[dict] = []

    last_row = last_data_row(ws)
    for row_number, row in enumerate(ws.iter_rows(min_row=3, max_row=last_row, values_only=True), start=3):
        file_id_raw = row[0]
        if file_id_raw is None:
            continue
        fid = norm_fid(file_id_raw)
        if fid is None:
            continue

        qtype = clean(row[2])
        if qtype.lower() == "connection":
            continue

        question_text = norm_text(row[6])
        if question_text is None:
            skipped.append(
                {
                    "sheet": SCORING_SHEET,
                    "row_number": row_number,
                    "file_id": file_id_raw,
                    "reason": "missing question text",
                }
            )
            continue

        repeat = row[3]
        key = (fid, norm_text(row[1]), repeat, question_text)
        entry = {
            "row_number": row_number,
            "file_id": file_id_raw,
            "story_title": row[1],
            "answer_start_time": row[7],
            "answer_transcript": row[9],
            "ground_truth_answer": row[10],
            "annotator1_score": row[11],
            "annotator1_rationale": row[12],
            "annotator2_score": row[13],
            "annotator2_rationale": row[14],
        }
        rows_by_key.setdefault(key, []).append(entry)

    return rows_by_key, skipped


def convert(input_path: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    wb = openpyxl.load_workbook(input_path, read_only=True, data_only=True)
    llm_ws = wb[LLM_SHEET]
    scoring_ws = wb[SCORING_SHEET]

    llm_row0 = next(llm_ws.iter_rows(min_row=1, max_row=1, values_only=True))
    llm_row1 = next(llm_ws.iter_rows(min_row=2, max_row=2, values_only=True))
    answer_columns = build_answer_columns(llm_row0, llm_row1)

    llm_by_key, llm_skipped = load_llm_rows(llm_ws, answer_columns)
    hum_by_key, hum_skipped = load_scoring_rows(scoring_ws)

    all_keys = set(llm_by_key) | set(hum_by_key)

    main_rows: list[dict] = []
    unmatched_llm: list[dict] = []
    unmatched_hum: list[dict] = []
    duplicate_keys: list[dict] = []
    disagreements: list[dict] = []
    start_time_mismatches: list[dict] = []
    question_num_by_file: dict[str, int] = {}

    for key in all_keys:
        llm_matches = llm_by_key.get(key, [])
        hum_matches = hum_by_key.get(key, [])

        if not hum_matches:
            for entry in llm_matches:
                unmatched_llm.append(
                    {
                        "sheet": LLM_SHEET,
                        "row_number": entry["row_number"],
                        "file_id": entry["file_id"],
                        "story_title": entry["story_title"],
                        "question_text": entry["question_text"],
                        "reason": f"no matching row in {SCORING_SHEET} for this "
                        "(file id, story, repeat #, question text) key",
                    }
                )
            continue

        if not llm_matches:
            for entry in hum_matches:
                unmatched_hum.append(
                    {
                        "sheet": SCORING_SHEET,
                        "row_number": entry["row_number"],
                        "file_id": entry["file_id"],
                        "story_title": entry["story_title"],
                        "reason": f"no matching row in {LLM_SHEET} for this "
                        "(file id, story, repeat #, question text) key",
                    }
                )
            continue

        if len(llm_matches) > 1 or len(hum_matches) > 1:
            for entry in llm_matches:
                duplicate_keys.append(
                    {
                        "sheet": LLM_SHEET,
                        "row_number": entry["row_number"],
                        "file_id": entry["file_id"],
                        "story_title": entry["story_title"],
                        "question_text": entry["question_text"],
                        "reason": "multiple rows share this (file id, story, repeat #, "
                        "question text) key -- excluded from output pending manual review",
                    }
                )
            for entry in hum_matches:
                duplicate_keys.append(
                    {
                        "sheet": SCORING_SHEET,
                        "row_number": entry["row_number"],
                        "file_id": entry["file_id"],
                        "story_title": entry["story_title"],
                        "reason": "multiple rows share this (file id, story, repeat #, "
                        "question text) key -- excluded from output pending manual review",
                    }
                )
            continue

        llm_entry = llm_matches[0]
        hum_entry = hum_matches[0]

        llm_start = norm_clock_seconds(llm_entry["answer_start_time"])
        hum_start = norm_clock_seconds(hum_entry["answer_start_time"])
        both_missing = llm_start is None and hum_start is None
        one_missing = (llm_start is None) != (hum_start is None)
        beyond_tolerance = (
            llm_start is not None
            and hum_start is not None
            and abs(llm_start - hum_start) > START_TIME_TOLERANCE_SECONDS
        )
        if not both_missing and (one_missing or beyond_tolerance):
            start_time_mismatches.append(
                {
                    "file_id": llm_entry["file_id"],
                    "story_title": llm_entry["story_title"],
                    "question_text": llm_entry["question_text"],
                    "llm_row_number": llm_entry["row_number"],
                    "llm_answer_start_time": llm_entry["answer_start_time"],
                    "scoring_row_number": hum_entry["row_number"],
                    "scoring_answer_start_time": hum_entry["answer_start_time"],
                }
            )

        annotator1 = norm_score(hum_entry["annotator1_score"])
        annotator2 = norm_score(hum_entry["annotator2_score"])
        if annotator1 is not None and annotator2 is not None and annotator1 == annotator2:
            consensus_3class = annotator1
        else:
            consensus_3class = None
            disagreements.append(
                {
                    "file_id": llm_entry["file_id"],
                    "story_title": llm_entry["story_title"],
                    "question_text": llm_entry["question_text"],
                    "scoring_row_number": hum_entry["row_number"],
                    "human_annotator_1_score": annotator1,
                    "human_annotator_1_rationale": hum_entry["annotator1_rationale"],
                    "human_annotator_2_score": annotator2,
                    "human_annotator_2_rationale": hum_entry["annotator2_rationale"],
                }
            )

        file_id = llm_entry["file_id"]
        question_num_by_file[file_id] = question_num_by_file.get(file_id, 0) + 1
        question_num = f"Q{question_num_by_file[file_id]}"

        shared_fields = {
            "student": file_id,
            "question_num": question_num,
            "story_title": llm_entry["story_title"],
            "question_type": llm_entry["question_type"],
            "repeat_num": llm_entry["repeat"],
            "story_text": llm_entry["story_text"],
            "passage_text": llm_entry["story_text"],
            "question_text": llm_entry["question_text"],
            "ground_truth_answer": hum_entry["ground_truth_answer"],
            "2class_human_groundtruth": "",
            "3class_human_groundtruth": consensus_3class if consensus_3class is not None else "",
            "human_annotator_1_score": annotator1 if annotator1 is not None else "",
            "human_annotator_1_rationale": hum_entry["annotator1_rationale"],
            "human_annotator_2_score": annotator2 if annotator2 is not None else "",
            "human_annotator_2_rationale": hum_entry["annotator2_rationale"],
            "llm_sheet_row": llm_entry["row_number"],
            "scoring_sheet_row": hum_entry["row_number"],
        }

        manual_text = clean(llm_entry["manual_transcript"])
        main_rows.append({**shared_fields, "modality": "manual", "student_answer": manual_text})

        for modality, text in llm_entry["answers"].items():
            main_rows.append({**shared_fields, "modality": modality, "student_answer": clean(text)})

    main_df = pd.DataFrame(main_rows)
    reports = {
        "unmatched_llm": pd.DataFrame(unmatched_llm),
        "unmatched_scoring": pd.DataFrame(unmatched_hum),
        "duplicate_keys": pd.DataFrame(duplicate_keys),
        "disagreements": pd.DataFrame(disagreements),
        "start_time_mismatches": pd.DataFrame(start_time_mismatches),
        "skipped_malformed": pd.DataFrame(llm_skipped + hum_skipped),
    }
    return main_df, reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Celerai-only converted sheet.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Skip merging with ROARS.csv; only write the celerai-only converted sheet.",
    )
    parser.add_argument("--roars-input", type=Path, default=config.DATASET_PATH)
    parser.add_argument("--final-output", type=Path, default=DEFAULT_FINAL_OUTPUT, help="Merged final sheet.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    main_df, reports = convert(args.input)

    write_table(main_df, args.output)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.report) as writer:
        for sheet_name, df in reports.items():
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    print(f"Converted rows written: {len(main_df)}")
    print(f"Celerai-only sheet: {args.output}")
    print(f"Report workbook: {args.report}")
    for sheet_name, df in reports.items():
        print(f"  {sheet_name}: {len(df)} row(s)")

    if args.no_merge:
        return

    if not args.roars_input.exists():
        raise FileNotFoundError(f"ROARS input file not found: {args.roars_input}")

    celerai_df = main_df.copy()
    celerai_df["dataset_source"] = DEFAULT_CELERAI_SOURCE_NAME
    roars_df = load_dataset(args.roars_input, DEFAULT_ROARS_SOURCE_NAME)
    combined = pd.concat([roars_df, celerai_df], ignore_index=True, sort=False)
    write_table(combined, args.final_output)

    print(f"\nFinal merged sheet: {args.final_output}")
    print(f"Combined rows: {len(combined)} ({len(roars_df)} roars + {len(celerai_df)} celerai)")


if __name__ == "__main__":
    main()
