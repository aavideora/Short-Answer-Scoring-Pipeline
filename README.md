# LLM-as-Judge Evaluation

This repository contains the ROARS+student interview reading-comprehension dataset and a pipeline for scoring student answers with an LLM judge, evaluating those labels against human annotations across multiple modalities, transcriptions, prompt styles, and exporting master result tables.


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

The zero-shot and few-shot templates are the author-provided ROARS prompts. Few-shot examples are fixed inside those templates; they are not sampled from the evaluation dataset. Batch run names end in `_author_prompts` so these results remain separate from earlier prompt reconstructions.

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

### Optimizing the Judge Prompt with GEPA

The repository contains two explicitly separate GEPA workflows:

- `scripts/optimize_roars_prompt_gepa.py` is the original standalone-GEPA custom-adapter experiment.
- `scripts/optimize_roars_prompt_dspy_gepa.py` is the primary DSPy experiment and calls
  `dspy.GEPA` on a one-predictor DSPy scoring program.

#### DSPy GEPA experiment

The DSPy experiment begins with a basic, data-independent 0/1/2 rubric rather than the
repository's hand-written few-shot prompt. This makes the existing few-shot prompt an
independent baseline and measures what DSPy GEPA learns from the training examples. The
metric gives GEPA both an ordinal utility score and textual feedback comparing Luna's
prediction with the human label. The split is by complete question group: six groups train
the optimizer and two groups are held out for candidate selection and validation reporting.

It uses `gpt-5.6-luna` with reasoning `none` as the scoring program and `gpt-5.6-sol`
with reasoning `medium` as the reflection model. Install the pinned environment first:

```bash
conda activate roars-judge
pip install -r requirements.txt
```

An optional two-call smoke test verifies both model endpoints before spending the search
budget:

```bash
python scripts/optimize_roars_prompt_dspy_gepa.py \
  --input data/roars/train.jsonl \
  --output-dir outputs/dspy_gepa/smoke_test \
  --smoke-test \
  --confirm-external-data
```

Run one independent 2,000-call optimization for every ROARS training condition:

```bash
python scripts/optimize_roars_prompt_dspy_gepa.py \
  --input data/roars/train.jsonl \
  --output-dir outputs/dspy_gepa/train_manual \
  --confirm-external-data

python scripts/optimize_roars_prompt_dspy_gepa.py \
  --input data/roars/train_gpt4o_context.jsonl \
  --output-dir outputs/dspy_gepa/train_gpt4o_context \
  --confirm-external-data

python scripts/optimize_roars_prompt_dspy_gepa.py \
  --input data/roars/train_gpt4o_no_prompt.jsonl \
  --output-dir outputs/dspy_gepa/train_gpt4o_no_prompt \
  --confirm-external-data

python scripts/optimize_roars_prompt_dspy_gepa.py \
  --input data/roars/train_qwen3tts_parakeet.jsonl \
  --output-dir outputs/dspy_gepa/train_qwen3tts_parakeet \
  --confirm-external-data

python scripts/optimize_roars_prompt_dspy_gepa.py \
  --input data/roars/train_qwen3tts_qwen3asr.jsonl \
  --output-dir outputs/dspy_gepa/train_qwen3tts_qwen3asr \
  --confirm-external-data
```

Run the extended Parakeet experiment with the same basic prompt, split, and seed but a
4,000-call budget:

```bash
python scripts/optimize_roars_prompt_dspy_gepa.py \
  --input data/roars/train_qwen3tts_parakeet.jsonl \
  --output-dir outputs/dspy_gepa/train_qwen3tts_parakeet_4000_seed0 \
  --max-metric-calls 4000 \
  --seed 0 \
  --confirm-external-data
```

Each run saves the seed and optimized instructions, serialized DSPy program, split manifest,
held-out predictions, QWK summary, and GEPA logs. The default budget is 2,000 metric calls
per optimization. A new empty output directory is required for every repeat.

Evaluate the basic seed and all five compiled programs on all five evaluation sets:

```bash
python scripts/evaluate_dspy_gepa_suite.py \
  --include-basic \
  --max-workers 40 \
  --confirm-external-data
```

This evaluates the compiled DSPy programs—not just their instruction strings—so DSPy's
field formatting and output parsing remain part of the tested system. Student data is sent
to the OpenAI API by the optimization and evaluation commands, which is why the confirmation
flag is required.

Completed seed-0 runs (September 17, 2026) are stored in:

- `outputs/dspy_gepa/train_manual`
- `outputs/dspy_gepa/train_gpt4o_context`
- `outputs/dspy_gepa/train_gpt4o_no_prompt`
- `outputs/dspy_gepa/train_qwen3tts_parakeet`
- `outputs/dspy_gepa/train_qwen3tts_qwen3asr`
- `outputs/dspy_gepa/train_qwen3tts_parakeet_4000_seed0`
- `outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260917T124537Z`

Held-out training-split results:

| Training condition | Basic-seed QWK | 2K DSPy-GEPA QWK |
|---|---:|---:|
| Manual/original | 0.8875 | 0.9095 |
| GPT-4o context | 0.6340 | 0.7968 |
| GPT-4o no prompt | 0.6177 | 0.8154 |
| Qwen3TTS to Parakeet | 0.6535 | 0.8097 |
| Qwen3TTS to Qwen3ASR | 0.6642 | 0.7909 |

External evaluation results:

| Evaluation set | Basic | Manual | GPT-4o context | GPT-4o no prompt | Parakeet | Qwen3ASR |
|---|---:|---:|---:|---:|---:|---:|
| Manual/original | 0.8332 | 0.8528 | 0.8710 | **0.8776** | 0.8646 | 0.8421 |
| GPT-4o context | 0.6801 | 0.7199 | 0.7328 | 0.7253 | **0.7458** | 0.7187 |
| GPT-4o no prompt | 0.6804 | 0.6967 | **0.7285** | 0.7120 | 0.6899 | 0.6862 |
| Qwen3TTS to Parakeet | 0.6281 | 0.7131 | **0.7195** | 0.7103 | 0.7088 | 0.7089 |
| Qwen3TTS to Qwen3ASR | 0.6373 | 0.6539 | **0.6956** | 0.6849 | 0.6708 | 0.6719 |

GEPA selected candidates using mean per-example ordinal utility; QWK was calculated
separately for reporting. None of the external evaluation files were supplied to GEPA during
optimization. All 30 cells above were produced in one paired run, with 10,308/10,308 valid
predictions. The manually written few-shot prompt is intentionally excluded because its
examples overlap the evaluation data. The GPT-4o-context-trained prompt generalized best,
winning three of the five evaluation sets. The separate 4K Parakeet experiment improved its
held-out training QWK from 0.8097 to 0.8648, but did not improve its matched external result.

#### Standalone GEPA custom-adapter experiment

`scripts/optimize_roars_prompt_gepa.py` makes a deterministic, group-level split of one
training JSONL: six question groups are used for GEPA feedback and two complete question
groups are held out for candidate selection and final QWK reporting. It uses
`gpt-5.6-luna` with reasoning `none` as the judge and `gpt-5.6-sol` with reasoning
`medium` as the GEPA reflection model. The default seed is a generic, data-independent
three-label rubric, so it does not leak the held-out examples into the starting prompt.
Student data is sent to the OpenAI API, so the explicit confirmation flag is required.

Run GEPA on the manual-transcript training data:

```bash
conda activate roars-judge
python scripts/optimize_roars_prompt_gepa.py \
  --input data/roars/train.jsonl \
  --output-dir outputs/gepa/train_manual \
  --confirm-external-data
```

Run GEPA on the Qwen3TTS-to-Parakeet training data:

```bash
conda activate roars-judge
python scripts/optimize_roars_prompt_gepa.py \
  --input data/roars/train_qwen3tts_parakeet.jsonl \
  --output-dir outputs/gepa/train_qwen3tts_parakeet \
  --confirm-external-data
```

The defaults give GEPA a stop target of 2,000 judge metric calls or $4.00 of Sol
reflection calls, whichever it reaches first. GEPA finishes an in-progress evaluation
batch, so the recorded call count can be slightly above 2,000. Luna judge calls are
metered separately and recorded in `summary.json`; the two default runs are configured
to stay below a combined $15 budget.
Each output directory contains the exact seed and best prompts, split manifest, GEPA
state, held-out predictions, QWK comparison, token usage, and estimated cost. Use a new
empty `--output-dir` when repeating an experiment so earlier results are preserved.

To refine the best Qwen3TTS-to-Parakeet prompt with a longer 4,000-call search, repeat
the command with a new GEPA seed and a separate output directory:

```bash
conda activate roars-judge
python scripts/optimize_roars_prompt_gepa.py \
  --input data/roars/train_qwen3tts_parakeet.jsonl \
  --seed-prompt outputs/gepa/train_qwen3tts_parakeet/best_prompt.txt \
  --output-dir outputs/gepa/train_qwen3tts_parakeet_long_seed1 \
  --max-metric-calls 4000 \
  --max-reflection-cost 3 \
  --seed 1 \
  --confirm-external-data
```

Use seeds `2` and `3` with matching new output directories for independent repeats.
Select the repeat using its held-out training score before evaluating the selected
prompt on the external evaluation sets.

## Raw Data & Annotations

Source recordings, per-run transcripts, and human scoring files, linked by collection date. These are the inputs everything downstream (`combined_llm_judged.csv`, the eval CSVs, the master workbook) is built from.

| Item | Description | Link |
| --- | --- | --- |
| Timestamped Manual transcripts and Human annotation file | Human-transcribed reference text, per item, with timestamps | `https://docs.google.com/spreadsheets/d/17MGGtB75tUHM_vNhrAqO-cDw2IlryANK/edit?gid=1993319496#gid=1993319496` |

> Note: `unformatted_celerai_data.xlsx` in this repo is the local copy used as pipeline input; the Drive link above is the canonical/versioned source.

## ASR Pipeline

Compares transcription quality (corpus-level WER/CER) across ASR engines and GPT-4o transcription prompt/context variants, using the corrected UCLA-matched evaluation methodology (Whisper `EnglishTextNormalizer`, corpus-level rather than macro-averaged WER).

- **Notebook:** `https://colab.research.google.com/drive/1u-31vLqg3xTwQFBJM1l6S7GJ17j5to2P?authuser=1`
- **Input (audio + reference transcripts) & Results of the experiment:** `https://docs.google.com/spreadsheets/d/1vwGiZGsVoB0iBISF1kPSSKmCUTLlRlNJPRMXm9Pcj2E/edit?gid=1309358468#gid=1309358468`

Pipelines compared: `whisper_large_v3`, `parakeet` (original + fine-tuned), `qwen3` (fine-tuned), and GPT-4o Transcribe under context, strict, low-story-impact, short-prompt (v1/v2), no-prompt, wrong-question (same/cross-story), story-only, and empty-audio probe conditions.

## Current Results

The shared master results workbook is generated at `outputs/reports/ROARS_master_results.xlsx`, capturing extensive benchmarking across manual inputs, ASR transcription engines (`whisper_large_v3`, `parakeet`, `qwen3`), prompt variations, and robustness/hallucination probes.

| Item | Link |
| --- | --- |
| Master results workbook (`ROARS_master_results.xlsx`) | `https://docs.google.com/spreadsheets/d/1QtEYo8kpGBg0WhzC67FvxryxvyEvv1rj/edit?usp=drive_web&ouid=115638508464086091147&rtpof=true` |
