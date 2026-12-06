# Experiment index

This clean repository keeps three completed or archived research stories plus one prepared V3 workflow. Follow the linked README for purpose, settings, commands, artifacts, results and caveats.

## 1. Paper DSPy-GEPA experiment

- **Dates:** September 18–20, 2026
- **Question:** How well do transcript-condition-specific GEPA prompts grade manual and ASR transcripts, and how do they transfer across transcript conditions?
- **Documentation:** [experiments/paper_dspy_gepa/README.md](../experiments/paper_dspy_gepa/README.md)
- **Optimization artifacts:** `outputs/dspy_gepa/paper_original/train_*_author_zero_shot_seed/`
- **Main evaluation:** `outputs/prompt_evaluation/paper_original/dspy_gepa_suite_luna_none_20260918T005324Z/`
- **Whisper extension:** the three `dspy_gepa_*whisper*temp0_20260920T*` evaluation directories listed in the experiment README.

This is the source of the September paper table. It includes the complete selected GEPA search records and saved evaluation predictions.

## 2. Matched 354-row DSPy-GEPA experiment

- **Question:** How do the six transcript-condition-specific GEPA prompts compare when every condition uses the same 714 training and 354 evaluation responses?
- **Documentation:** [experiments/paper_dspy_gepa_matched_354/README.md](../experiments/paper_dspy_gepa_matched_354/README.md)
- **Corrected datasets:** `data/roars_matched_354_v2/`
- **V1 optimization artifacts:** `outputs/dspy_gepa/paper_matched_354_v1/`
- **V1 evaluation artifacts:** `outputs/prompt_evaluation/paper_matched_354_v1/`

V1 completed, but its Qwen condition used a newer transcript source rather than
the historical paper source. Its Qwen evaluation row and Qwen-trained prompt
column are not replication results. The corrected v2 datasets preserve the exact
historical 640/341 Qwen transcripts and add only the 74/13 original blanks; no
paid v2 optimization or evaluation has run yet.

## 3. Configurable paper V3 workflow (prepared, not run)

- **Question:** How do selected transcript-specific GEPA prompts perform on the supplied dataset's requested evaluation modalities?
- **Documentation:** [experiments/paper_dspy_gepa_v3/README.md](../experiments/paper_dspy_gepa_v3/README.md)
- **Condition plan:** `experiments/paper_dspy_gepa_v3/conditions.tsv`
- **Runner:** `scripts/run_paper_v3.sh`
- **State:** waiting for the supplied dataset, exact filenames and user-selected training/evaluation modalities; no paid V3 calls have run.

V3 consumes already-prepared train/eval JSONL files and does not build a new
dataset. Its modality list is configurable rather than fixed at six conditions.

## 4. Qwen3-ASR MM GEPA follow-up

- **Question:** How do GEPA reflection minibatch size and reflection instructions affect a prompt optimized on the Qwen3-ASR transcript condition?
- **Documentation:** [experiments/qwen3asr_mm_gepa_test/README.md](../experiments/qwen3asr_mm_gepa_test/README.md)
- **Optimization artifacts:** `outputs/dspy_gepa/qwen3asr_mm_gepa_test/`
- **Evaluation artifacts:** `outputs/prompt_evaluation/qwen3asr_mm_gepa_test/`

Only the seven successful optimization runs and four completed evaluation groups are retained. Failed-network, cancelled and oversized attempts are excluded from the clean repository.

## Scope of this clean repository

Not included: exploratory, abandoned or redundant runs outside these documented research stories.
