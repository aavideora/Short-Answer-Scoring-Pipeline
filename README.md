# ROARS Dataset and LLM-as-Judge Evaluation

This repository contains the ROARS reading-comprehension dataset and a small
pipeline for scoring student answers with an LLM judge, evaluating those labels
against human annotations, and exporting result tables.

The dataset is available for non-commercial use with attribution under
CC BY-NC 4.0.

## Setup

```bash
conda create -n roars-judge python=3.10
conda activate roars-judge
pip install -r requirements.txt
```

For OpenAI-hosted models, set:

```bash
export OPENAI_API_KEY="your-token"
```

For Hugging Face or another OpenAI-compatible endpoint, set:

```bash
export HF_BASE_URL="https://your-endpoint.example/v1"
export HF_MODEL="your-model-or-deployment-name"
export HF_API_TOKEN="your-token"  # omit for public endpoints
```

Do not commit tokens. See `.env.example` for supported variables.

## Folder Structure

```text
.
├── ROARS.csv                         # source dataset
├── ROARS_datadictionary.csv          # dataset column definitions
├── ROARS_RC_assessment.pdf           # assessment material
├── handwritten_answers.zip           # original handwritten-answer artifact
├── run.sh                            # root pipeline runner
├── src/roars_pipeline/               # pipeline code
│   ├── config.py                     # paths, defaults, columns, sheet settings
│   ├── prompts.py                    # judge prompts
│   ├── scoring.py                    # model scoring stage
│   ├── evaluate*.py                  # metric stages
│   └── export*.py                    # workbook and Google Sheets payload exports
└── outputs/
    ├── predictions/                  # model prediction CSVs
    ├── eval/                         # metric and analysis CSVs
    ├── reports/                      # workbook reports
    └── google_sheets/                # prepared Google Sheets payloads
```

## Data Flow

```text
ROARS.csv
  -> src/roars_pipeline/scoring.py
  -> outputs/predictions/ROARS_llm_judged.csv
  -> src/roars_pipeline/evaluate*.py
  -> outputs/eval/ROARS_llm_judge_metrics*.csv
  -> src/roars_pipeline/export_workbook.py
  -> outputs/reports/ROARS_master_results.xlsx
  -> src/roars_pipeline/export_google_sheets.py
  -> outputs/google_sheets/roars_google_sheets_payload.json
```

`scoring.py` is the only stage that calls an LLM. For each nonblank
`student_answer`, the model receives the scoring prompt, optional few-shot
examples, either `passage_text` or `story_text`, `question_text`, and
`student_answer`. It writes two prediction columns per run:

```text
llm_judge_2class_<run_name>
llm_judge_3class_<run_name>
```

Evaluation scripts compare those prediction columns against
`2class_human_groundtruth` and `3class_human_groundtruth`. Blank student answers
are retained in the dataset but skipped during scoring and evaluation.

Evaluation files:

| File | Purpose |
| --- | --- |
| `evaluate.py` | Overall summary metrics: precision, recall, F1, and kappa. |
| `evaluate_detailed.py` | Overall confusion matrix and per-class F1. |
| `evaluate_by_modality.py` | Written vs. spoken summary and per-class metrics. |

## Commands

Use `run.sh` from the repository root:

```bash
./run.sh smoke      # dry-run scoring config, then regenerate metrics/exports
./run.sh score      # call the configured LLM and update predictions
./run.sh evaluate   # regenerate metrics under outputs/eval
./run.sh export     # regenerate workbook and Google Sheets payload
./run.sh all        # score, evaluate, and export
```

Defaults live in `src/roars_pipeline/config.py`. Override the scoring model and
run name with environment variables or CLI flags:

```bash
RUN_NAME=qwen36_27b_fewshot_passage_v1 ./run.sh export

./run.sh score \
  --model gpt-4.1 \
  --run-name gpt41_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage
```

For Qwen endpoints that support disabling thinking, pass `--disable-thinking`.
Use `--rescore` only when you intentionally want to overwrite existing labels
for the same run name. Otherwise, the scorer resumes from
`outputs/predictions/ROARS_llm_judged.csv` and skips rows already labeled for
that run.

### Qwen or other OpenAI-compatible endpoints

The scorer works against Hugging Face or any endpoint exposing
`/v1/chat/completions`. After setting `HF_BASE_URL` / `HF_MODEL` / `HF_API_TOKEN`
(see Setup), validate the config without spending API calls using `--dry-run`:

```bash
./run.sh score \
  --run-name qwen36_27b_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage \
  --disable-thinking \
  --dry-run
```

Drop `--dry-run` to run or resume scoring. If the endpoint rejects
`chat_template_kwargs`, rerun without `--disable-thinking`. Then regenerate
metrics and exports:

```bash
RUN_NAME=qwen36_27b_fewshot_passage_v1 ./run.sh evaluate
RUN_NAME=qwen36_27b_fewshot_passage_v1 ./run.sh export
```

## Reproducing The Evaluation

The model predictions for every run are committed in
`outputs/predictions/ROARS_llm_judged.csv`. The `evaluate` and `export` stages
recompute all metric tables directly from that file, so the published results
can be reproduced without re-running any model:

```bash
conda activate roars-judge   # see Setup
./run.sh evaluate            # regenerate outputs/eval/*.csv for every run
./run.sh export              # rebuild the workbook and Google Sheets payload
```

These two stages make no API calls and require no keys. They are deterministic:
the regenerated `outputs/eval/*.csv` files are byte-identical to the committed
ones. The workbook and Google Sheets payload embed the current date, so they may
show as modified in `git status` even when the metrics are unchanged; discard
that noise with `git checkout -- outputs/`.

Do not run `./run.sh score` or `./run.sh all` to reproduce results. The `score`
stage calls the LLMs to regenerate predictions; it requires API endpoints, costs
money, and is not bit-for-bit reproducible. Re-score only when intentionally
producing a new run.

## Inputs And Outputs

Main inputs:

- `ROARS.csv`
- endpoint/model settings from CLI flags or environment variables
- optional existing predictions in `outputs/predictions/ROARS_llm_judged.csv`

Main outputs:

- `outputs/predictions/ROARS_llm_judged.csv`
- `outputs/eval/ROARS_llm_judge_metrics.csv`
- `outputs/eval/ROARS_llm_judge_metrics_detailed.csv`
- `outputs/eval/ROARS_llm_judge_metrics_detailed_written.csv`
- `outputs/eval/ROARS_llm_judge_metrics_detailed_spoken.csv`
- `outputs/reports/ROARS_master_results.xlsx`
- `outputs/google_sheets/roars_google_sheets_payload.json`

The Google Sheets payload is prepared for upsert by `run_id`; it is not uploaded
automatically.

## Current Results

The current recommended setup is `Qwen/Qwen3.6-27B`, few-shot prompting, and
question-specific passage context. Evaluation uses the 981 rows with nonblank
student answers: 698 written responses and 283 spoken responses.

| Condition | Task | Qwen3.6-27B QWK/LWK | Macro F1 | Partial F1 |
| --- | --- | ---: | ---: | ---: |
| Overall | 2-class | 0.933 | 0.967 | - |
| Overall | 3-class | 0.901 | 0.699 | 0.241 |
| Written | 2-class | 0.959 | 0.980 | - |
| Written | 3-class | 0.916 | 0.693 | 0.200 |
| Spoken | 2-class | 0.863 | 0.932 | - |
| Spoken | 3-class | 0.858 | 0.696 | 0.302 |

The shared results table is maintained in
[Global_Evaluation_Results](https://docs.google.com/spreadsheets/d/1jpwJNx-R6Gaa0J-FBx3fQzuDVzZM8moaB8Poj0CihIY/edit).
