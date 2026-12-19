# Robust Answer Scoring with DSPy-GEPA

**[View live demo →](https://aavideora.github.io/Short-Answer-Scoring-Pipeline/demo/)**

How closely does an LLM agree with human graders when speech recognition introduces errors into children’s answers? I compared manual transcripts with five speech-to-text versions and tested whether optimizing the grading prompt improved agreement.

## Experiments


This repository studies LLM grading of children's reading-comprehension answers on the public ROARS dataset. It is a cleaned research record containing three connected experiments and one prepared configurable workflow:

1. **Paper experiment (September 18–20, 2026):** DSPy-GEPA prompts trained and evaluated across manual, GPT-4o, Parakeet, Qwen3-ASR and Whisper transcripts.
2. **Matched 354-row paper experiment:** the six transcript conditions rebuilt with identical 714-row training and 354-row evaluation membership for one complete rerun.
3. **Qwen3-ASR MM follow-up:** a minibatch-size and reflection-prompt study using the Qwen3-ASR transcript condition.
4. **Paper V3 workflow:** a prepared runner for an externally supplied dataset where the user selects which transcript modalities train GEPA prompts and which are evaluated.

## Which experiment should I read?

- **[Paper DSPy-GEPA experiment](experiments/paper_dspy_gepa/README.md):** Start here for the original September paper results. These are the authoritative historical paper values. The saved evaluation sets are not all the same size: Manual has 354 rows, the main ASR conditions have 341, and Whisper has 340.
- **[Matched 354-row DSPy-GEPA experiment](experiments/paper_dspy_gepa_matched_354/README.md):** A later follow-up that makes all six conditions use the same 714 training and 354 evaluation responses. The completed **V1** run accidentally used a newer Qwen transcript source, so its Qwen row and Qwen-trained prompt column are not strict paper-replication results. **V2** contains corrected Qwen input datasets using the historical September transcripts, but V2 has not been optimized or evaluated.
- **[Qwen3-ASR MM experiment](experiments/qwen3asr_mm_gepa_test/README.md):** A separate follow-up using Qwen3-ASR multimodal (MM) transcripts to study GEPA reflection minibatch size and reflection-prompt variants. It is not the paper replication and is not the Qwen source used by the matched-354 V1 run.
- **[Configurable paper V3 workflow](experiments/paper_dspy_gepa_v3/README.md):** Prepared but not run. It consumes supplied JSONL train/eval files without a builder and trains GEPA prompts only for explicitly selected modalities.

In short: use the **Paper experiment** to review the reported September table, the **Matched 354-row experiment** to study equal row membership, and the **Qwen3-ASR MM experiment** for the separate prompt-optimization follow-up.

## Start here

- [Experiment index](docs/EXPERIMENTS.md)
- [Live demo](https://aavideora.github.io/Short-Answer-Scoring-Pipeline/demo/) · [Demo documentation](demo/README.md)
- [Paper DSPy-GEPA experiment](experiments/paper_dspy_gepa/README.md)
- [Matched 354-row DSPy-GEPA experiment](experiments/paper_dspy_gepa_matched_354/README.md)
- [Configurable paper V3 workflow](experiments/paper_dspy_gepa_v3/README.md)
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
│   ├── roars_v2/                     # Whisper and Qwen3-ASR MM JSONL
│   └── roars_matched_354/            # matched 714/354 paper-rerun JSONL
├── experiments/
│   ├── paper_dspy_gepa/
│   ├── paper_dspy_gepa_matched_354/
│   └── qwen3asr_mm_gepa_test/
├── outputs/
│   ├── dspy_gepa/
│   │   ├── paper_original/           # September optimization runs
│   │   ├── paper_matched_354_v1/     # new matched optimization runs
│   │   └── qwen3asr_mm_gepa_test/
│   └── prompt_evaluation/
│       ├── paper_original/           # September evaluation runs
│       ├── paper_matched_354_v1/     # new complete evaluation
│       └── qwen3asr_mm_gepa_test/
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

For the externally evaluated paper or follow-up result, open the corresponding folder under `outputs/prompt_evaluation/`: `comparison.md` is the easiest score table to read and `summary.json` is the machine-readable record. The main completed paper table is [`comparison_normalized.md`](outputs/prompt_evaluation/paper_original/dspy_gepa_suite_luna_none_20260918T005324Z/comparison_normalized.md), and its statistical-significance results are in [`significance.md`](outputs/prompt_evaluation/paper_original/dspy_gepa_suite_luna_none_20260918T005324Z/significance.md). Only inspect `gepa_run/` when auditing how GEPA developed and selected candidates.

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

ROARS is public and the source CSV, dictionary and assessment PDF are included. Derived JSONL files used by the retained experiments are under `data/`.

Keep these distinctions when reading the results:

- Qwen3-ASR is a transcript source; it is not the grading model.
- GEPA ordinal utility selected candidates, while QWK is the reported evaluation metric.
- Internal optimization validation and external evaluation are different.
- The historical manual, main-ASR and Whisper evaluations contain 354, 341 and 340 rows respectively. Original paper-facing values are preserved; common-row recalculations are separately labeled in the paper experiment README.
- The matched paper experiment uses the same 354 evaluation responses and 714 training responses for every transcript condition.
