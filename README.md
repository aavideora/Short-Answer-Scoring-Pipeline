# ROARS Dataset and LLM-as-Judge Evaluation

This repository contains the ROARS reading-comprehension dataset and the
scripts/results used to evaluate LLM-as-judge scoring.

The dataset is available for non-commercial use with attribution under
CC BY-NC 4.0.

## Current evaluation

The current recommended setup is:

- Model: `Qwen/Qwen3.6-27B`
- Provider: an OpenAI-compatible Hugging Face endpoint
- Prompt: few-shot
- Context: question-specific passage
- Tasks:
  - binary scoring: incorrect (`0`) or correct (`1`)
  - three-class scoring: incorrect (`0`), partial (`1`), or correct (`2`)

There are 1,068 dataset rows. Evaluation uses the 981 rows with nonblank student
answers:

- 698 written responses
- 283 spoken responses

Blank answers are retained in the dataset but skipped during API scoring.

## Main results

| Condition | Task | Qwen3.6-27B QWK/LWK | Macro F1 | Partial F1 |
| --- | --- | ---: | ---: | ---: |
| Overall | 2-class | 0.933 | 0.967 | — |
| Overall | 3-class | 0.901 | 0.699 | 0.241 |
| Written | 2-class | 0.959 | 0.980 | — |
| Written | 3-class | 0.916 | 0.693 | 0.200 |
| Spoken | 2-class | 0.863 | 0.932 | — |
| Spoken | 3-class | 0.858 | 0.696 | 0.302 |

Qwen3.6-27B achieved strong overall ordinal agreement and improved spoken
three-class QWK relative to the GPT-4.1 few-shot passage run. Its main weakness
is partial-credit classification: only 16 of 95 human-labeled partial answers
were predicted as partial.

The shared results table is maintained in
[Global_Evaluation_Results](https://docs.google.com/spreadsheets/d/1jpwJNx-R6Gaa0J-FBx3fQzuDVzZM8moaB8Poj0CihIY/edit).

## Repository contents

| File | Purpose |
| --- | --- |
| `ROARS.csv` | Source dataset |
| `ROARS_datadictionary.csv` | Dataset column definitions |
| `ROARS_RC_assessment.pdf` | Reading-comprehension assessment material |
| `llm_judge_scoring.py` | Configurable OpenAI-compatible scoring runner |
| `evaluate_llm_judge.py` | Combined summary metrics in `eval/` |
| `evaluate_llm_judge_detailed.py` | Combined confusion matrix and per-class metrics in `eval/` |
| `evaluate_llm_judge_detailed_by_modality.py` | Written and spoken detailed metrics in `eval/` |
| `export_roars_workbook.py` | Builds `ROARS_master_results.xlsx` |
| `export_google_sheets_payload.py` | Builds rows for the shared Google Sheet |
| `RUN_QWEN.md` | Detailed endpoint and execution instructions |
| `requirements.txt` | Python dependencies for scoring and exports |

Generated prediction and metric files are committed so results can be inspected
without rerunning the endpoint.

## Committed results

The following generated artifacts are intentionally kept in the repository:

- `ROARS_llm_judged.csv`: dataset plus LLM-judge prediction columns
- `eval/ROARS_llm_judge_metrics.csv`: overall summary metrics
- `eval/ROARS_llm_judge_metrics_detailed.csv`: overall detailed metrics
- `eval/ROARS_llm_judge_metrics_detailed_written.csv`: written-response
  summary and per-class metrics
- `eval/ROARS_llm_judge_metrics_detailed_spoken.csv`: spoken-response summary
  and per-class metrics
- `ROARS_master_results.xlsx`: workbook version of the dataset and results
- `outputs/google_sheets/roars_google_sheets_payload.json`: rows prepared for
  the shared Google Sheet

Local cache files, one-off debugging exports, ASR repair artifacts, and machine
specific files are ignored. If they need to be retained locally, keep them under
`archive/`; that folder is intentionally not part of the pushed repository.

## Data flow

The pipeline has four stages: source data, model scoring, metric generation, and
shareable result exports.

```text
ROARS.csv
  -> llm_judge_scoring.py
  -> ROARS_llm_judged.csv
  -> evaluate_llm_judge*.py
  -> eval/ROARS_llm_judge_metrics*.csv
  -> export_roars_workbook.py
  -> ROARS_master_results.xlsx
  -> export_google_sheets_payload.py
  -> outputs/google_sheets/roars_google_sheets_payload.json
```

### 1. Source data

`ROARS.csv` is the source dataset. The scorer requires these columns:

- `story_text`: full story text
- `passage_text`: question-specific passage text
- `question_text`: reading-comprehension question
- `student_answer`: student response to score
- `2class_human_groundtruth`: human binary label
- `3class_human_groundtruth`: human three-class label

The human labels are not sent as the answer to score. They are used to select
few-shot examples and later to evaluate model predictions.

### 2. Model scoring

`llm_judge_scoring.py` is the only script that calls an LLM endpoint. It reads
from `ROARS.csv` on a fresh run. If `ROARS_llm_judged.csv` already exists, it
resumes from that file by default so previous model columns are preserved.

For each nonblank `student_answer`, the model receives:

- the scoring system prompt for either the 2-class or 3-class task
- few-shot examples when `--prompt-mode few_shot` is used
- either `passage_text` or `story_text`, controlled by `--context-mode`
- `question_text`
- `student_answer`

The model is expected to return only a label:

- 2-class task: `0` incorrect or `1` correct
- 3-class task: `0` incorrect, `1` partial, or `2` correct

The scorer writes two prediction columns to `ROARS_llm_judged.csv` for each
run:

```text
llm_judge_2class_<run_name>
llm_judge_3class_<run_name>
```

Blank student answers are retained in the dataset but skipped during API
scoring. Metric scripts also filter them out.

### 3. Metric generation

Metric scripts read `ROARS_llm_judged.csv` and compare model prediction columns
against the human ground-truth columns.

| Script | Reads | Writes | Purpose |
| --- | --- | --- | --- |
| `evaluate_llm_judge.py` | `ROARS_llm_judged.csv` | `eval/ROARS_llm_judge_metrics.csv` | Overall precision, recall, F1, and weighted kappa by run/task |
| `evaluate_llm_judge_detailed.py` | `ROARS_llm_judged.csv` | `eval/ROARS_llm_judge_metrics_detailed.csv` | Overall detailed metrics, including confusion matrices and per-class F1 |
| `evaluate_llm_judge_detailed_by_modality.py` | `ROARS_llm_judged.csv` | `eval/ROARS_llm_judge_metrics_detailed_written.csv`, `eval/ROARS_llm_judge_metrics_detailed_spoken.csv` | Written/spoken metrics with both summary columns and per-class metrics |

The written/spoken non-detailed CSVs are intentionally not kept. The detailed
written/spoken files already contain the summary columns plus the per-class
breakdown.

### 4. Result exports

`export_roars_workbook.py` reads the detailed written/spoken metric files in
`eval/` and writes `ROARS_master_results.xlsx`. The workbook is the clean local
result artifact and contains:

- `summary_results`
- `per_class_results`
- `key_results`

`export_google_sheets_payload.py` reads the same workbook-building logic and
writes `outputs/google_sheets/roars_google_sheets_payload.json`. This JSON is
formatted for the shared Google Sheet tabs:

- `Results`
- `ROARS_per_class_results`

The Google Sheets payload is not uploaded automatically. It is a prepared
upsert payload keyed by `run_id`, so rows can be replaced instead of duplicated.

## Environment setup

The scripts require Python 3.10+.

Using conda:

```bash
conda create -n roars-judge python=3.10
conda activate roars-judge
pip install -r requirements.txt
```

## Configure an endpoint

The endpoint must implement the OpenAI-compatible `/v1/chat/completions` API.
For OpenAI-hosted GPT models, set only your OpenAI API key and omit
`--base-url`:

```bash
export OPENAI_API_KEY="your-token"
```

For Hugging Face or another OpenAI-compatible endpoint, set the endpoint URL and
model/deployment identifier:

```bash
export HF_BASE_URL="https://your-endpoint.example/v1"
export HF_MODEL="Qwen/Qwen3.6-27B"
```

If authentication is required:

```bash
export HF_API_TOKEN="your-token"
```

Do not commit tokens. See `.env.example` for the supported variables.

## Run scoring

The scorer writes two columns per run to `ROARS_llm_judged.csv`:

```text
llm_judge_2class_<run_name>
llm_judge_3class_<run_name>
```

Use a stable, unique `--run-name` for each model/prompt/context combination.
Existing committed columns include GPT-3.5, GPT-4, GPT-4.1, GPT-4o-mini, and
Qwen3.6 runs.

First validate the data and configuration without making API calls. For the
current Qwen run:

```bash
python llm_judge_scoring.py \
  --run-name qwen36_27b_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage \
  --disable-thinking \
  --dry-run
```

Run a ten-row smoke test:

```bash
python llm_judge_scoring.py \
  --run-name qwen36_27b_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage \
  --disable-thinking \
  --limit 10
```

Run or resume the full Qwen evaluation:

```bash
python llm_judge_scoring.py \
  --run-name qwen36_27b_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage \
  --disable-thinking
```

The runner checkpoints progress in `ROARS_llm_judged.csv` and skips valid labels
already present for the same run name.

### OpenAI GPT runs

For OpenAI-hosted GPT models, omit `--base-url` and do not use
`--disable-thinking`. These examples reproduce the committed GPT run names.

GPT-3.5 zero-shot, passage context:

```bash
python llm_judge_scoring.py \
  --model gpt-3.5-turbo \
  --run-name gpt35_zeroshot_passage_v1 \
  --prompt-mode zero_shot \
  --context-mode passage
```

GPT-3.5 few-shot, passage context:

```bash
python llm_judge_scoring.py \
  --model gpt-3.5-turbo \
  --run-name gpt35_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage
```

GPT-4 zero-shot, passage context:

```bash
python llm_judge_scoring.py \
  --model gpt-4 \
  --run-name gpt4_zeroshot_passage_v1 \
  --prompt-mode zero_shot \
  --context-mode passage
```

GPT-4.1 zero-shot, passage context:

```bash
python llm_judge_scoring.py \
  --model gpt-4.1 \
  --run-name gpt41_zeroshot_passage_v1 \
  --prompt-mode zero_shot \
  --context-mode passage
```

GPT-4.1 few-shot, passage context:

```bash
python llm_judge_scoring.py \
  --model gpt-4.1 \
  --run-name gpt41_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage
```

GPT-4.1 zero-shot, full-story context:

```bash
python llm_judge_scoring.py \
  --model gpt-4.1 \
  --run-name gpt41_zeroshot_fullstory_v1 \
  --prompt-mode zero_shot \
  --context-mode full_story
```

GPT-4.1 few-shot, full-story context:

```bash
python llm_judge_scoring.py \
  --model gpt-4.1 \
  --run-name gpt41_fewshot_fullstory_v1 \
  --prompt-mode few_shot \
  --context-mode full_story
```

Model availability can vary by OpenAI account and over time. If a legacy model
identifier is unavailable, replace `--model` with the accessible deployment name
while keeping the same `--run-name` only if you intentionally want to overwrite
or resume that exact historical run.

## Generate metrics

```bash
python evaluate_llm_judge.py
python evaluate_llm_judge_detailed.py
python evaluate_llm_judge_detailed_by_modality.py
python export_roars_workbook.py
```

The detailed modality script generates separate written and spoken files that
include both summary columns and per-class metrics. The workbook contains
summary, per-class, and key-results tabs.

## Prepare Google Sheets rows

```bash
python export_google_sheets_payload.py \
  --run-name qwen36_27b_fewshot_passage_v1
```

This creates `outputs/google_sheets/roars_google_sheets_payload.json` for:

- `Results!A:P`
- `ROARS_per_class_results!A:I`

Rows must be upserted using `run_id` as the unique key to prevent duplicates.

See [RUN_QWEN.md](RUN_QWEN.md) for additional operational details.
