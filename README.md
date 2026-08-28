# ROARS Dataset and LLM-as-Judge Evaluation

This repository contains the ROARS reading-comprehension dataset and a pipeline for scoring student answers with an LLM judge, evaluating those labels against human annotations across multiple modalities, transcriptions, prompt styles, and exporting master result tables.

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
├── ROARS.csv                       # source dataset
├── ROARS_datadictionary.csv        # dataset column definitions
├── ROARS_RC_assessment.pdf         # assessment material
├── unformatted_celerai_data.xlsx   # CelerAI integration data source
├── handwritten_answers.zip         # original handwritten-answer artifact
├── run.sh                          # root pipeline runner
├── combined_data_experiment.sh     # batch multi-model/modality experiment script
├── src/roars_pipeline/             # pipeline code
│   ├── config.py                   # paths, defaults, columns, sheet settings
│   ├── prompts.py                  # judge prompts
│   ├── scoring.py                  # model scoring stage
│   ├── evaluate*.py                # metric stages
│   └── export*.py                  # workbook and Google Sheets payload exports
└── outputs/
    ├── predictions/                # model prediction CSVs (e.g., combined_llm_judged.csv)
    ├── eval/                       # default metric and analysis CSVs
    ├── eval_combined/              # multi-condition and robustness experiment metrics
    ├── reports/                    # workbook reports (ROARS_master_results.xlsx)
    └── google_sheets/              # prepared Google Sheets payloads
```

## Data Flow

```text
ROARS.csv / CelerAI data
  -> src/roars_pipeline/scoring.py
  -> outputs/predictions/combined_llm_judged.csv
  -> src/roars_pipeline/evaluate*.py
  -> outputs/eval_combined/combined_llm_judge_metrics*.csv
  -> src/roars_pipeline/export_workbook.py (via --input-dir outputs/eval_combined)
  -> outputs/reports/ROARS_master_results.xlsx
```

`scoring.py` is the only stage that calls an LLM. For each nonblank `student_answer`, the model receives the scoring prompt, optional few-shot examples, passage/story context, question text, and student answer.

Evaluation scripts compare prediction columns against human ground-truth labels (`2class_human_groundtruth` and `3class_human_groundtruth`).

Evaluation files under `outputs/eval_combined/`:

| File Pattern / Script     | Purpose                                                               |
| ------------------------- | --------------------------------------------------------------------- |
| `evaluate.py`             | Overall summary metrics: precision, recall, F1, and kappa.            |
| `evaluate_detailed.py`    | Overall confusion matrix and per-class F1 (including partial credit). |
| `evaluate_by_modality.py` | Written vs. spoken summary and per-class metrics.                     |

## Commands

Use `run.sh` from the repository root:

```bash
./run.sh smoke      # dry-run scoring config, then regenerate metrics/exports
./run.sh score      # call the configured LLM and update predictions
./run.sh evaluate   # regenerate metrics under outputs/eval (or custom path)
./run.sh export     # regenerate workbook and Google Sheets payload
./run.sh all        # score, evaluate, and export
```

### Evaluating Combined Experiments & Custom Directories

To evaluate a custom predictions file (such as combined multi-modality or ASR transcription test outputs) into a separate evaluation directory:

```bash
./run.sh evaluate \
  --input outputs/predictions/combined_llm_judged.csv \
  --output-dir outputs/eval_combined
```

### Rebuilding the Master Results Workbook

To compile all experimental configurations from `outputs/eval_combined/` into your master Excel report:

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)/src
python -m roars_pipeline.export_workbook \
  --input-dir outputs/eval_combined \
  --output outputs/reports/ROARS_master_results.xlsx
```

## Raw Data & Annotations

Source recordings, per-run transcripts, and human scoring files, linked by collection date. These are the inputs everything downstream (`combined_llm_judged.csv`, the eval CSVs, the master workbook) is built from.

| Item | Description | Link |
| --- | --- | --- |
| Raw audio (round 1) | Original student-response recordings, round 1 collection | `[ADD G DRIVE LINK]` |
| Raw audio (round 2, +60 files) | Additional student-response recordings, round 2 collection | `[ADD G DRIVE LINK]` |
| Timestamped transcripts — manual | Human-transcribed reference text, per item, with timestamps | `[ADD G DRIVE LINK]` |
| Timestamped transcripts — ASR (all engines) | Per-run ASR output (Whisper, Parakeet, Parakeet fine-tuned, Qwen3 fine-tuned, GPT-4o transcribe variants), timestamped and named by run | `[ADD G DRIVE LINK]` |
| Human annotation file — Lisa | Annotator 1 scores + rationale, manual-transcript answers | `[ADD G DRIVE LINK]` |
| Human annotation file — Heather | Annotator 2 scores + rationale, manual-transcript answers | `[ADD G DRIVE LINK]` |
| CelerAI raw scoring sheet | Source scoring sheet prior to ROARS-format conversion | `[ADD G DRIVE LINK]` |

> Note: `unformatted_celerai_data.xlsx` in this repo is the local copy used as pipeline input; the Drive link above is the canonical/versioned source.

## ASR Pipeline

Compares transcription quality (corpus-level WER/CER) across ASR engines and GPT-4o transcription prompt/context variants, using the corrected UCLA-matched evaluation methodology (Whisper `EnglishTextNormalizer`, corpus-level rather than macro-averaged WER).

- **Notebook:** `[ADD IPYNB LINK]`
- **Input (audio + reference transcripts):** `[ADD G DRIVE LINK]`
- **Results (`WER_all_rounds_results.xlsx`):** `[ADD G DRIVE LINK]`

Pipelines compared: `whisper_large_v3`, `parakeet` (original + fine-tuned), `qwen3` (fine-tuned), and GPT-4o Transcribe under context, strict, low-story-impact, short-prompt (v1/v2), no-prompt, wrong-question (same/cross-story), story-only, and empty-audio probe conditions.

## Current Results

The shared master results workbook is generated at `outputs/reports/ROARS_master_results.xlsx`, capturing extensive benchmarking across manual inputs, ASR transcription engines (`whisper_large_v3`, `parakeet`, `qwen3`), prompt variations, and robustness/hallucination probes.

| Item | Link |
| --- | --- |
| Master results workbook (`ROARS_master_results.xlsx`) | `[ADD G DRIVE LINK]` |
| Predictions (`combined_llm_judged.csv`) | `[ADD G DRIVE LINK]` |
| Per-condition eval CSVs (`outputs/eval_combined/`) | `[ADD G DRIVE LINK]` |
| Data-conversion / QC report (`celerai_conversion_report.xlsx`) | `[ADD G DRIVE LINK]` |

The shared live results table is maintained in
[Global_Evaluation_Results](https://docs.google.com/spreadsheets/d/1jpwJNx-R6Gaa0J-FBx3fQzuDVzZM8moaB8Poj0CihIY/edit).