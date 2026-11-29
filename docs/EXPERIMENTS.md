# Experiment index

This clean repository keeps two research stories. Follow the linked README for purpose, settings, commands, artifacts, results and caveats.

## 1. Paper DSPy-GEPA experiment

- **Dates:** September 18–20, 2026
- **Question:** How well do transcript-condition-specific GEPA prompts grade manual and ASR transcripts, and how do they transfer across transcript conditions?
- **Documentation:** [experiments/paper_dspy_gepa/README.md](../experiments/paper_dspy_gepa/README.md)
- **Optimization artifacts:** `outputs/dspy_gepa/train_*_author_zero_shot_seed/`
- **Main evaluation:** `outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/`
- **Whisper extension:** the three `dspy_gepa_*whisper*temp0_20260920T*` evaluation directories listed in the experiment README.

This is the source of the September paper table. It includes the complete selected GEPA search records and saved evaluation predictions.

## 2. Qwen3-ASR MM GEPA follow-up

- **Question:** How do GEPA reflection minibatch size and reflection instructions affect a prompt optimized on the Qwen3-ASR transcript condition?
- **Documentation:** [experiments/qwen3asr_mm_gepa_test/README.md](../experiments/qwen3asr_mm_gepa_test/README.md)
- **Optimization artifacts:** `outputs/dspy_gepa/qwen3asr_mm_gepa_test/`
- **Evaluation artifacts:** `outputs/prompt_evaluation/qwen3asr_mm_gepa_test/`

Only the seven successful optimization runs and four completed evaluation groups are retained. Failed-network, cancelled and oversized attempts are excluded from the clean repository.

## Scope of this clean repository

Not included: exploratory, abandoned or redundant runs outside these two documented research stories.
