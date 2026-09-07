"""Shared paths and defaults for the ROARS pipeline."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "ROARS.csv"
DATA_DICTIONARY_PATH = PROJECT_ROOT / "ROARS_datadictionary.csv"
ASSESSMENT_PATH = PROJECT_ROOT / "ROARS_RC_assessment.pdf"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
EVAL_DIR = OUTPUTS_DIR / "eval"
REPORTS_DIR = OUTPUTS_DIR / "reports"
GOOGLE_SHEETS_DIR = OUTPUTS_DIR / "google_sheets"

PREDICTIONS_PATH = PREDICTIONS_DIR / "ROARS_llm_judged.csv"
SUMMARY_METRICS_PATH = EVAL_DIR / "ROARS_llm_judge_metrics.csv"
DETAILED_METRICS_PATH = EVAL_DIR / "ROARS_llm_judge_metrics_detailed.csv"
DETAILED_WRITTEN_METRICS_PATH = EVAL_DIR / "ROARS_llm_judge_metrics_detailed_written.csv"
DETAILED_SPOKEN_METRICS_PATH = EVAL_DIR / "ROARS_llm_judge_metrics_detailed_spoken.csv"
WORKBOOK_PATH = REPORTS_DIR / "ROARS_master_results.xlsx"
GOOGLE_SHEETS_PAYLOAD_PATH = GOOGLE_SHEETS_DIR / "roars_google_sheets_payload.json"

DEFAULT_MODEL = "Qwen/Qwen3.6-27B"
DEFAULT_PROMPT_MODE = "few_shot"
DEFAULT_CONTEXT_MODE = "passage"
DEFAULT_RUN_NAME = "qwen36_27b_fewshot_passage_author_prompts_v1"

TEMPERATURE = 0
MAX_RETRIES = 5
RETRY_BASE_DELAY_SECONDS = 2
INVALID_LABEL_VALUE = "ERROR"
MAX_WORKERS = 8
SAVE_EVERY_ROWS = 100
REQUEST_TIMEOUT_SECONDS = 60
SKIP_EMPTY_STUDENT_ANSWER = False

STUDENT_ANSWER_COLUMN = "student_answer"
MODALITY_COLUMN = "modality"
TWO_CLASS_GOLD_COLUMN = "2class_human_groundtruth"
THREE_CLASS_GOLD_COLUMN = "3class_human_groundtruth"

REQUIRED_SCORING_COLUMNS = [
    "story_text",
    "passage_text",
    "question_text",
    STUDENT_ANSWER_COLUMN,
    TWO_CLASS_GOLD_COLUMN,
    THREE_CLASS_GOLD_COLUMN,
]

SPREADSHEET_ID = "1jpwJNx-R6Gaa0J-FBx3fQzuDVzZM8moaB8Poj0CihIY"
SPREADSHEET_URL = f"https://docs.google.com/spreadsheets/d/{SPREADSHEET_ID}/edit"
RESULTS_SHEET = "Results"
PER_CLASS_SHEET = "ROARS_per_class_results"
