#!/usr/bin/env python3
"""
Run LLM-as-a-judge scoring for the ROARS dataset.

Dependencies:
    pip install pandas openai openpyxl

The provider must expose an OpenAI-compatible chat-completions endpoint.
Configuration can be supplied with command-line arguments or environment variables.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import pandas as pd
from openai import APIError, APITimeoutError, OpenAI, RateLimitError


# ----------------------------
# Configuration
# ----------------------------
MODEL_NAME = "gpt-4.1-mini"
INPUT_FILE_PATH = "ROARS.csv"
OUTPUT_FILE_PATH = "ROARS_llm_judged.csv"

PROMPT_MODE = "few_shot"  # Options: "zero_shot", "few_shot"
CONTEXT_MODE = "passage"  # Options: "passage", "full_story"
RUN_NAME = "gpt41_mini_fewshot_passage_v1"

TEMPERATURE = 0
MAX_RETRIES = 5
RETRY_BASE_DELAY_SECONDS = 2
INVALID_LABEL_VALUE = "ERROR"
MAX_WORKERS = 8
SAVE_EVERY_ROWS = 100
SKIP_EMPTY_STUDENT_ANSWER = True
REQUEST_TIMEOUT_SECONDS = 60
RESUME_INCOMPLETE_ROWS_ONLY = True
RESUME_FROM_OUTPUT_FILE_IF_AVAILABLE = True


TWO_CLASS_SYSTEM_PROMPT = """You are evaluating students' reading comprehension.
Students have been asked to read a short story and answer reading comprehension questions.
You will be given a story, a question, and a student response.
Your task is to classify student responses as correct or incorrect.
You will be given a story, a question, and a student response.
If the student's response is correct you will respond "1".
If the student's response is wrong you will respond "0".
Return exactly one character: 0 or 1. Do not explain your answer."""


THREE_CLASS_SYSTEM_PROMPT = """You are evaluating students' reading comprehension.
Students have been asked to read a short story and answer reading comprehension questions.
You will be given a story, a question, and a student response.
Your task is to classify student responses as wrong, partially correct, or correct.
An answer is wrong if it does not answer the question correctly.
An answer is partially correct if it gets part of the answer, but leaves out important information.
An answer is correct if it answers the question and includes the key information.
If the student's response is wrong you will respond "0".
If the student's response is partially correct you will respond "1".
If the student's response is correct you will respond "2".
Return exactly one character: 0, 1, or 2. Do not explain your answer."""


REQUIRED_COLUMNS = [
    "story_text",
    "passage_text",
    "question_text",
    "student_answer",
    "2class_human_groundtruth",
    "3class_human_groundtruth",
]


def build_user_prompt(story_text: str, question_text: str, student_answer: str) -> str:
    return f"""Story:
{story_text}

Question:
{question_text}

Student Response:
{student_answer}"""


def build_messages(
    system_prompt: str,
    few_shot_examples: list[dict[str, str]],
    user_prompt: str,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for example in few_shot_examples:
        messages.append({"role": "user", "content": example["user"]})
        messages.append({"role": "assistant", "content": example["assistant"]})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def get_output_column_names() -> tuple[str, str]:
    suffix = RUN_NAME.strip()
    if not suffix:
        return "llm_judge_2class", "llm_judge_3class"
    return f"llm_judge_2class_{suffix}", f"llm_judge_3class_{suffix}"


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def has_valid_label(value: object, allowed_labels: set[str]) -> bool:
    return normalize_text(value) in allowed_labels


def row_already_scored(row: pd.Series, output_2class_column: str, output_3class_column: str) -> bool:
    return has_valid_label(row.get(output_2class_column, ""), {"0", "1"}) and has_valid_label(
        row.get(output_3class_column, ""), {"0", "1", "2"}
    )


def read_table(input_path: Path) -> pd.DataFrame:
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path, encoding="utf-8-sig")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(input_path)
    raise ValueError(f"Unsupported input format: {input_path.suffix}")


def write_table(df: pd.DataFrame, output_path: Path) -> None:
    suffix = output_path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        return
    if suffix in {".xlsx", ".xls"}:
        df.to_excel(output_path, index=False)
        return
    raise ValueError(f"Unsupported output format: {output_path.suffix}")


def extract_first_valid_label(raw_text: str, allowed_labels: set[str]) -> Optional[str]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned in allowed_labels:
        return cleaned

    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        parsed = None

    if isinstance(parsed, dict):
        for key in ("label", "score", "answer"):
            value = str(parsed.get(key, "")).strip()
            if value in allowed_labels:
                return value

    final_match = re.fullmatch(
        r"(?:final(?:\s+answer)?|answer|label|score)\s*[:=]\s*([0-2])[.!]?",
        cleaned,
        flags=re.IGNORECASE,
    )
    if final_match and final_match.group(1) in allowed_labels:
        return final_match.group(1)

    nonempty_lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if nonempty_lines:
        final_line = nonempty_lines[-1].rstrip(".")
        if final_line in allowed_labels:
            return final_line
    return None


def get_context_column_name() -> str:
    if CONTEXT_MODE == "passage":
        return "passage_text"
    if CONTEXT_MODE == "full_story":
        return "story_text"
    raise ValueError(f"Unsupported CONTEXT_MODE: {CONTEXT_MODE}")


def build_few_shot_examples(df: pd.DataFrame, label_column: str, labels: list[str]) -> list[dict[str, str]]:
    context_column = get_context_column_name()
    examples: list[dict[str, str]] = []

    for label in labels:
        example_row = df[
            df[label_column].map(normalize_text).eq(label)
            & df["student_answer"].map(normalize_text).ne("")
            & df[context_column].map(normalize_text).ne("")
            & df["question_text"].map(normalize_text).ne("")
        ].head(1)

        if example_row.empty:
            raise ValueError(f"Could not find few-shot example for label {label} in {label_column}")

        row = example_row.iloc[0]
        examples.append(
            {
                "user": build_user_prompt(
                    normalize_text(row[context_column]),
                    normalize_text(row["question_text"]),
                    normalize_text(row["student_answer"]),
                ),
                "assistant": label,
            }
        )

    return examples


def get_few_shot_examples(df: pd.DataFrame) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if PROMPT_MODE == "zero_shot":
        return [], []
    if PROMPT_MODE != "few_shot":
        raise ValueError(f"Unsupported PROMPT_MODE: {PROMPT_MODE}")

    two_class_examples = build_few_shot_examples(df, "2class_human_groundtruth", ["0", "1"])
    three_class_examples = build_few_shot_examples(df, "3class_human_groundtruth", ["0", "1", "2"])
    return two_class_examples, three_class_examples


def call_judge(
    client: OpenAI,
    model_name: str,
    system_prompt: str,
    few_shot_examples: list[dict[str, str]],
    user_prompt: str,
    allowed_labels: set[str],
    disable_thinking: bool,
) -> str:
    last_error: Optional[Exception] = None
    messages = build_messages(system_prompt, few_shot_examples, user_prompt)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            request_kwargs: dict[str, object] = {
                "model": model_name,
                "temperature": TEMPERATURE,
                "messages": messages,
                "timeout": REQUEST_TIMEOUT_SECONDS,
            }
            if disable_thinking:
                request_kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False}
                }

            response = client.chat.completions.create(
                **request_kwargs,
            )
            raw_output = (response.choices[0].message.content or "").strip()
            parsed_label = extract_first_valid_label(raw_output, allowed_labels)
            if parsed_label is not None:
                return parsed_label

            print(f"  Invalid model output after attempt {attempt}/{MAX_RETRIES}: {raw_output!r}")
            last_error = ValueError(f"No valid label found in output: {raw_output!r}")

        except (APIError, APITimeoutError, RateLimitError) as exc:
            last_error = exc
            print(f"  API error on attempt {attempt}/{MAX_RETRIES}: {exc}")
        except Exception as exc:
            last_error = exc
            print(f"  Unexpected error on attempt {attempt}/{MAX_RETRIES}: {exc}")

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_BASE_DELAY_SECONDS * attempt)

    print(f"  Returning fallback value because all attempts failed: {last_error}")
    return INVALID_LABEL_VALUE


def score_row(
    api_key: str,
    base_url: str,
    model_name: str,
    index: int,
    row: pd.Series,
    context_column: str,
    two_class_examples: list[dict[str, str]],
    three_class_examples: list[dict[str, str]],
    disable_thinking: bool,
) -> tuple[int, str, str, str, str]:
    student_id = normalize_text(row.get("student", ""))
    question_num = normalize_text(row.get("question_num", ""))
    story_text = normalize_text(row[context_column])
    question_text = normalize_text(row["question_text"])
    student_answer = normalize_text(row["student_answer"])

    if SKIP_EMPTY_STUDENT_ANSWER and not student_answer:
        print(f"  Skipping API call for row {index + 1}: empty student_answer")
        return index, student_id, question_num, INVALID_LABEL_VALUE, INVALID_LABEL_VALUE

    client_kwargs = {"api_key": api_key or "public-endpoint"}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)
    user_prompt = build_user_prompt(story_text, question_text, student_answer)

    two_class_label = call_judge(
        client=client,
        model_name=model_name,
        system_prompt=TWO_CLASS_SYSTEM_PROMPT,
        few_shot_examples=two_class_examples,
        user_prompt=user_prompt,
        allowed_labels={"0", "1"},
        disable_thinking=disable_thinking,
    )
    three_class_label = call_judge(
        client=client,
        model_name=model_name,
        system_prompt=THREE_CLASS_SYSTEM_PROMPT,
        few_shot_examples=three_class_examples,
        user_prompt=user_prompt,
        allowed_labels={"0", "1", "2"},
        disable_thinking=disable_thinking,
    )

    return index, student_id, question_num, two_class_label.strip(), three_class_label.strip()


def env_first(*names: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score ROARS with an OpenAI-compatible LLM endpoint."
    )
    parser.add_argument("--input", default=INPUT_FILE_PATH, help="Input CSV/XLSX path.")
    parser.add_argument("--output", default=OUTPUT_FILE_PATH, help="Output CSV/XLSX path.")
    parser.add_argument(
        "--base-url",
        default=env_first("LLM_BASE_URL", "HF_BASE_URL"),
        help="OpenAI-compatible API base URL. Env: LLM_BASE_URL or HF_BASE_URL.",
    )
    parser.add_argument(
        "--model",
        default=env_first("LLM_MODEL", "HF_MODEL") or MODEL_NAME,
        help="Endpoint model/deployment identifier. Env: LLM_MODEL or HF_MODEL.",
    )
    parser.add_argument(
        "--run-name",
        default=env_first("LLM_RUN_NAME") or RUN_NAME,
        help="Stable suffix used for output columns.",
    )
    parser.add_argument(
        "--api-key",
        default=env_first(
            "LLM_API_KEY",
            "HF_API_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "OPENAI_API_KEY",
        ),
        help="API key. May be omitted for a public endpoint.",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=("zero_shot", "few_shot"),
        default=PROMPT_MODE,
    )
    parser.add_argument(
        "--context-mode",
        choices=("passage", "full_story"),
        default=CONTEXT_MODE,
    )
    parser.add_argument("--max-workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY_ROWS)
    parser.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT_SECONDS)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most this many pending rows; useful for endpoint smoke tests.",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send Qwen-compatible enable_thinking=false chat-template options.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration/data and print the planned run without API calls.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Read from --input even if --output already exists.",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Reprocess rows that already have valid labels for this run name.",
    )
    return parser.parse_args()


def validate_run_name(run_name: str) -> str:
    cleaned = run_name.strip()
    if not cleaned:
        raise ValueError("--run-name cannot be empty.")
    if not re.fullmatch(r"[A-Za-z0-9_]+", cleaned):
        raise ValueError("--run-name may contain only letters, numbers, and underscores.")
    return cleaned


def main() -> None:
    global PROMPT_MODE, CONTEXT_MODE, RUN_NAME
    global MAX_WORKERS, SAVE_EVERY_ROWS, REQUEST_TIMEOUT_SECONDS
    global RESUME_INCOMPLETE_ROWS_ONLY, RESUME_FROM_OUTPUT_FILE_IF_AVAILABLE

    args = parse_args()
    PROMPT_MODE = args.prompt_mode
    CONTEXT_MODE = args.context_mode
    RUN_NAME = validate_run_name(args.run_name)
    MAX_WORKERS = args.max_workers
    SAVE_EVERY_ROWS = args.save_every
    REQUEST_TIMEOUT_SECONDS = args.timeout
    RESUME_INCOMPLETE_ROWS_ONLY = not args.rescore
    RESUME_FROM_OUTPUT_FILE_IF_AVAILABLE = not args.no_resume

    if MAX_WORKERS < 1:
        raise ValueError("--max-workers must be at least 1.")
    if SAVE_EVERY_ROWS < 1:
        raise ValueError("--save-every must be at least 1.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least 1.")

    input_path = Path(args.input)
    output_path = Path(args.output)
    api_key = args.api_key.strip()
    base_url = args.base_url.strip().rstrip("/")

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    source_path = input_path
    if RESUME_FROM_OUTPUT_FILE_IF_AVAILABLE and output_path.exists():
        source_path = output_path

    df = read_table(source_path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    context_column = get_context_column_name()
    output_2class_column, output_3class_column = get_output_column_names()
    if output_2class_column not in df.columns:
        df[output_2class_column] = ""
    if output_3class_column not in df.columns:
        df[output_3class_column] = ""

    two_class_examples, three_class_examples = get_few_shot_examples(df)

    total_rows = len(df)
    print(f"Loaded {total_rows} rows from {source_path}")
    print(f"Using model: {args.model}")
    print(f"API base URL: {base_url or 'OpenAI default'}")
    print(f"Authentication: {'configured' if api_key else 'public/no key'}")
    print(f"Prompt mode: {PROMPT_MODE}")
    print(f"Context mode: {CONTEXT_MODE} -> {context_column}")
    print(f"Run name: {RUN_NAME}")
    print(f"Qwen thinking disabled: {args.disable_thinking}")
    print(f"Writing results to: {output_path}")
    print(f"Using parallel workers: {MAX_WORKERS}")
    print(f"Output columns: {output_2class_column}, {output_3class_column}")
    print(f"2-class few-shot examples: {len(two_class_examples)}")
    print(f"3-class few-shot examples: {len(three_class_examples)}")

    all_pending_indices = [
        index
        for index, row in df.iterrows()
        if not RESUME_INCOMPLETE_ROWS_ONLY
        or not row_already_scored(row, output_2class_column, output_3class_column)
    ]
    pending_indices = all_pending_indices
    if args.limit is not None:
        pending_indices = pending_indices[: args.limit]
    already_scored_rows = total_rows - len(all_pending_indices)
    deferred_rows = len(all_pending_indices) - len(pending_indices)
    print(f"Rows already scored and skipped: {already_scored_rows}")
    print(f"Rows to process in this run: {len(pending_indices)}")
    if deferred_rows:
        print(f"Pending rows deferred by --limit: {deferred_rows}")

    if args.dry_run:
        print("Dry run complete. No API calls were made and no output was written.")
        return

    completed_rows = 0
    executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    try:
        futures = [
            executor.submit(
                score_row,
                api_key,
                base_url,
                args.model,
                index,
                df.iloc[index],
                context_column,
                two_class_examples,
                three_class_examples,
                args.disable_thinking,
            )
            for index in pending_indices
        ]

        for future in as_completed(futures):
            index, student_id, question_num, two_class_label, three_class_label = future.result()
            df.at[index, output_2class_column] = two_class_label
            df.at[index, output_3class_column] = three_class_label

            completed_rows += 1
            print(
                f"Processed row {index + 1}/{total_rows}"
                f" | completed={completed_rows}/{len(pending_indices)}"
                f" | student={student_id or 'N/A'}"
                f" | question_num={question_num or 'N/A'}"
            )

            if completed_rows % SAVE_EVERY_ROWS == 0:
                write_table(df, output_path)
                print(f"Checkpoint saved after {completed_rows} rows -> {output_path}")
    except KeyboardInterrupt:
        print("\nKeyboardInterrupt received. Saving partial progress before exit.")
        write_table(df, output_path)
        executor.shutdown(wait=False, cancel_futures=True)
        print(f"Partial output saved to: {output_path}")
        return
    finally:
        executor.shutdown(wait=True, cancel_futures=False)

    write_table(df, output_path)
    valid_two_class = sum(
        has_valid_label(df.at[index, output_2class_column], {"0", "1"})
        for index in pending_indices
    )
    valid_three_class = sum(
        has_valid_label(df.at[index, output_3class_column], {"0", "1", "2"})
        for index in pending_indices
    )
    error_rows = sum(
        not row_already_scored(df.iloc[index], output_2class_column, output_3class_column)
        for index in pending_indices
    )
    print(f"Finished. Output saved to: {output_path}")
    print(
        "Run summary: "
        f"processed={len(pending_indices)}, "
        f"valid_2class={valid_two_class}, "
        f"valid_3class={valid_three_class}, "
        f"rows_with_missing_or_invalid_labels={error_rows}"
    )


if __name__ == "__main__":
    main()
