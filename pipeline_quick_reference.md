# ROARS pipeline — quick reference

Short, actionable summary of the pipeline steps, inputs, outputs, and verification commands.

---

## Overview
- Entrypoint: `./run.sh`
- Main stages:
  - `score` — generate LLM judgments
  - `evaluate` — compute metrics vs human ground truth
  - `export` — create XLSX report and Google Sheets payload

---

## Key config & files
- Scripts: `src/roars_pipeline/`
  - scoring: `src/roars_pipeline/scoring.py`
  - evaluation: `src/roars_pipeline/evaluate*.py`
  - export: `src/roars_pipeline/export_workbook.py`, `export_google_sheets.py`
  - config: `src/roars_pipeline/config.py`
- Important working files:
  - Input / predictions: `outputs/predictions/ROARS_llm_judged.csv`
  - Eval outputs: `outputs/eval/ROARS_llm_judge_metrics*.csv`
  - Report workbook: `outputs/reports/ROARS_master_results.xlsx`
  - Google Sheets payload: `outputs/google_sheets/roars_google_sheets_payload.json`
- Default run name: `qwen36_27b_fewshot_passage_author_prompts_v1` (override via `RUN_NAME=...` or `--run-name`)

---

## Environment variables (set in `run.sh`)
- `OPENAI_API_KEY`, `HF_BASE_URL`, `HF_MODEL`, `HF_API_TOKEN`
- `PYTHONPATH` is set to `./src` so modules run with `python -m roars_pipeline.<module>`

---

## ./run.sh score — detailed
- Command: `./run.sh score [scoring args...]`
- Inputs:
  - base dataset columns in `outputs/predictions/ROARS_llm_judged.csv` (story, passage_text, question_text, student_answer, 2/3-class human ground truth)
  - model config + credentials from env
  - `RUN_NAME` determines output column suffix
- Process:
  - Select the author-provided zero-shot or fixed few-shot templates
  - For each dataset row, build 2-class and 3-class requests and call the configured LLM endpoint
  - Parse LLM responses into labels
- Outputs (written into same CSV):
  - New columns: `llm_judge_2class_<RUN_NAME>`, `llm_judge_3class_<RUN_NAME>`
  - Updated file: `outputs/predictions/ROARS_llm_judged.csv`
- Goal: produce machine judgments aligned with human-labeled examples for later comparison

---

## ./run.sh evaluate — detailed
- Command: `./run.sh evaluate`
- Inputs:
  - `outputs/predictions/ROARS_llm_judged.csv` (must contain LLM judgment columns from `score`)
- Process:
  - `evaluate` → compute summary metrics per run (2-class & 3-class)
  - `evaluate_detailed` → per-class metrics + confusion matrices
  - `evaluate_by_modality` → repeat detailed metrics split by `modality` (written/spoken)
- Outputs:
  - `outputs/eval/ROARS_llm_judge_metrics.csv`
  - `outputs/eval/ROARS_llm_judge_metrics_detailed.csv`
  - `outputs/eval/ROARS_llm_judge_metrics_detailed_written.csv`
  - `outputs/eval/ROARS_llm_judge_metrics_detailed_spoken.csv`
- Goal: produce standardized CSV metrics used by the reporting/export step

---

## ./run.sh export — detailed
- Command: `./run.sh export [--run-name NAME]` or `RUN_NAME=... ./run.sh export`
- Inputs:
  - metrics under `outputs/eval/` and possibly `outputs/predictions/`
- Process:
  - `export_workbook` → generates `outputs/reports/ROARS_master_results.xlsx` (tabs: summary / per_class / key_results)
  - `export_google_sheets` → generates `outputs/google_sheets/roars_google_sheets_payload.json` (maps to Google Spreadsheet ID configured in repo)
  - Note: `export` creates payload; it does NOT itself POST to Google Sheets
- Outputs:
  - `outputs/reports/ROARS_master_results.xlsx`
  - `outputs/google_sheets/roars_google_sheets_payload.json`
- Goal: produce artifacts for human review and for a separate upload/sync process to update the live Google Sheet

---

## How to verify generated files equal repo originals
- If files are tracked in git and you regenerated them:
  - Check diffs:
    - git diff -- outputs/predictions/ROARS_llm_judged.csv outputs/eval/*.csv outputs/reports/* outputs/google_sheets/*
  - Or compare HEAD copies explicitly:
    - git show HEAD:outputs/predictions/ROARS_llm_judged.csv > /tmp/orig_judged.csv
    - diff -u /tmp/orig_judged.csv outputs/predictions/ROARS_llm_judged.csv
  - Or check checksums:
    - sha256sum /tmp/orig_*.csv outputs/predictions/ROARS_llm_judged.csv outputs/eval/*.csv
- To inspect Google Sheets payload:
  - pretty-print: `python -m json.tool outputs/google_sheets/roars_google_sheets_payload.json | less`
- To compare against live Google Sheet you must either:
  - Download the sheet (CSV/XLSX) and diff, or
  - Use Google Sheets API / an uploader to apply payload and confirm, or
  - Manually open the sheet URL (configured in `config.py`) and inspect tabs `Results` and `ROARS_per_class_results`

---

## Useful commands (run from repo root)
- Run scoring/eval/export:
  - `./run.sh score`
  - `./run.sh evaluate`
  - `./run.sh export`
- Check tracked file equality:
  - `git diff -- outputs/predictions/ROARS_llm_judged.csv outputs/eval/*.csv outputs/reports/* outputs/google_sheets/*`
- Extract HEAD copy and compare:
  - `git show HEAD:outputs/eval/ROARS_llm_judge_metrics.csv > /tmp/orig_metrics.csv`
  - `diff -u /tmp/orig_metrics.csv outputs/eval/ROARS_llm_judge_metrics.csv`
- Show payload:
  - `python -m json.tool outputs/google_sheets/roars_google_sheets_payload.json | less`

---

## Quick tips
- If `git status --short` shows nothing, files are tracked and likely identical to HEAD.
- `score` may overwrite existing `llm_judge_*_<run>` columns — use different `RUN_NAME` to keep multiple runs.
- `export` only generates payloads/artifacts; a separate step is required to push to Google Sheets.
- When debugging prompts/labels, inspect `src/roars_pipeline/scoring.py` to see prompt templates and parsing logic.

---
