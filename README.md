# ROARS DSPy-GEPA answer-scoring experiments

This repository studies LLM grading of children's reading-comprehension answers on the public ROARS dataset. It is a cleaned research record containing two connected experiments:

1. **Paper experiment (September 18–20, 2026):** DSPy-GEPA prompts trained and evaluated across manual, GPT-4o, Parakeet, Qwen3-ASR and Whisper transcripts.
2. **Qwen3-ASR MM follow-up:** a minibatch-size and reflection-prompt study using the Qwen3-ASR transcript condition.

## Start here

- [Experiment index](docs/EXPERIMENTS.md)
- [Qwen3-ASR MM interactive demo](demo/README.md)
- [Paper DSPy-GEPA experiment](experiments/paper_dspy_gepa/README.md)
- [Qwen3-ASR MM experiment](experiments/qwen3asr_mm_gepa_test/README.md)
- [Qwen3-ASR MM split audit](docs/qwen3asr_mm_split.md)

## Repository layout

```text
.
├── ROARS.csv                         # public source dataset
├── ROARS_datadictionary.csv
├── ROARS_RC_assessment.pdf
├── data/
│   ├── roars/                        # September paper train/eval JSONL
│   └── roars_v2/                     # Whisper and Qwen3-ASR MM JSONL
├── experiments/
│   ├── paper_dspy_gepa/
│   └── qwen3asr_mm_gepa_test/
├── outputs/
│   ├── dspy_gepa/<run>/
│   │   ├── optimized_instruction.txt # final human-readable GEPA prompt
│   │   └── summary.json              # internal optimization result
│   └── prompt_evaluation/<evaluation>/
│       ├── comparison.md             # readable external score table
│       └── summary.json              # settings and machine-readable results
├── prompts/                          # Qwen follow-up reflection templates
├── scripts/                          # dataset, optimization, evaluation, analysis
├── src/roars_pipeline/               # shared prompt, scoring and metric code
└── tests/                            # offline unit tests
```

## Quick answer: where are the result and final GEPA prompt?

For any completed optimization folder under `outputs/dspy_gepa/`:

- **`optimized_instruction.txt`** is the final human-readable grading prompt GEPA produced.
- **`summary.json`** contains the run configuration and internal optimization/validation result.
- **`optimized_program.json`** is the complete serialized DSPy program used for evaluation.

For the externally evaluated paper or follow-up result, open the corresponding folder under `outputs/prompt_evaluation/`: `comparison.md` is the easiest score table to read and `summary.json` is the machine-readable record. The main completed paper table is [`comparison_normalized.md`](outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/comparison_normalized.md), and its statistical-significance results are in [`significance.md`](outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/significance.md). Only inspect `gepa_run/` when auditing how GEPA developed and selected candidates.

## Setup and offline verification

The work used the `roars-judge` Conda environment. Install the recorded Python dependencies if that environment is not already available:

```bash
python -m pip install -r requirements.txt
```

Run the offline tests without making API calls:

```bash
conda run -n roars-judge env PYTHONPATH=src \
  python -m unittest discover -s tests -v
```

Optimization and evaluation commands call paid external models and send transcript data to the configured API. Read the experiment README and use a new output directory before rerunning them. Existing completed artifacts should not be overwritten.

## Data and interpretation

ROARS is public and the source CSV, dictionary and assessment PDF are included. Derived JSONL files used by the two retained experiments are under `data/`.

Keep these distinctions when reading the results:

- Qwen3-ASR is a transcript source; it is not the grading model.
- GEPA ordinal utility selected candidates, while QWK is the reported evaluation metric.
- Internal optimization validation and external evaluation are different.
- The historical manual, main-ASR and Whisper evaluations contain 354, 341 and 340 rows respectively. Original paper-facing values are preserved; common-row recalculations are separately labeled in the paper experiment README.
