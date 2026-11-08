# Experiment index

Start with the relevant section, then its linked report. This index is a map of
experiment families, not a list of every output directory. Updated November 8, 2026.
Paths describe local evidence; some historical files are untracked/local-only.
Verify availability and Git status in the current checkout before relying on them.

## 1. Original scoring and dataset integration

Purpose: compare author zero-/few-shot grading prompts and models on manual,
written/spoken and ASR responses, including combined ROARS/CelerAI data.

- Start: [root README](../README.md) and [pipeline quick reference](../pipeline_quick_reference.md).
- Code: `run.sh`, `combined_data_experiment.sh`, `src/roars_pipeline/`.
- Inputs: `ROARS.csv`, `unformatted_celerai_data.xlsx`, `data/celerai/`.
- Evidence: `outputs/predictions/`, `outputs/eval_combined/`,
  `outputs/reports/ROARS_master_results.xlsx`.
- Status: established pipeline with many historical configurations. Select results
  by recorded model, prompt and modality; the master workbook is not interchangeable
  with the later DSPy-GEPA paper table. External ASR sources are linked in the README.

## 2. DSPy-GEPA

### 2.1 Paper-table source runs — primary historical reference

These artifacts match the documented big table and the values discussed with the
user. The actual submitted manuscript has not been independently checked here.

- Main suite: [September 18 comparison](../outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/comparison.md).
- Main scores/settings: `outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/summary.json`.
- Training artifacts: `outputs/dspy_gepa/train_*_author_zero_shot_seed/`.
- Shared code: `scripts/optimize_roars_prompt_dspy_gepa.py` and
  `scripts/evaluate_dspy_gepa_suite.py`.
- Setup: author three-class zero-shot seed, Luna/no reasoning judge, Sol/medium
  reflection, seed 0 and 2,000 metric calls. GEPA selected by ordinal utility;
  QWK was reported separately. This is a suite of modality-trained prompts,
  not one universal winning prompt.

Key external-evaluation values from that documented table:

| Eval transcripts | Author zero-shot | Manual-trained GEPA | Context-trained GEPA |
|---|---:|---:|---:|
| Manual | 0.8415 | 0.8698 | 0.8813 |
| GPT-4o context | 0.6957 | 0.7338 | 0.7028 |
| GPT-4o no prompt | 0.6731 | 0.7158 | 0.7061 |
| Parakeet | 0.6876 | 0.7003 | 0.6918 |
| Qwen3-ASR | 0.6723 | 0.6829 | 0.6675 |
| Whisper | 0.6799 | 0.7027 | 0.6782 |

The [root README](../README.md) contains the full matrix, including every trained
prompt column and the significance description. The Parakeet-trained prompt's
matched-condition score is **0.7195**; do not substitute a separate long-run score.

Whisper additions completing the table:

| Contribution | Directory under `outputs/prompt_evaluation/` |
|---|---|
| Whisper-trained prompt on original eval sets | `dspy_gepa_whisper_five_eval_luna_none_temp0_20260920T163341Z` |
| Original five GEPA prompts on Whisper eval | `dspy_gepa_five_prompts_whisper_eval_luna_none_temp0_20260920T164022Z` |
| Author zero-shot and manual-trained prompt on Whisper | `dspy_gepa_manual_author_whisper_eval_luna_none_temp0_20260920T165331Z` |

**Known comparability caveat:** historical manual eval has 354 rows, main ASR
evals 341, and Whisper 340. The 13 additional manual rows are originally blank
target-0 answers. Old manual zero-shot changes from 0.8415 to **0.8157** when its
saved predictions are restricted to the matching 341. Manual-trained GEPA changes
from 0.8698 to **0.8496**. These are offline subset recalculations, not new runs.
Within-dataset scores remain valid; cross-modality gaps and recovery percentages
need common-row analysis. Keep original and corrected results separately labeled.
The older **0.8582** manual zero-shot figure is internal validation, not this eval.

### 2.2 Current follow-ups

**New Qwen3-ASR MM minibatch/reflection study:**

- Start: [experiment notebook](../experiments/qwen3asr_mm_gepa_test/README.md).
- Results: `outputs/dspy_gepa/qwen3asr_mm_gepa_test/` and
  `outputs/prompt_evaluation/qwen3asr_mm_gepa_test/`.
- Best observed ASR eval: native GEPA reflection, **MB5, 0.8397 QWK**.
- Same prompt on paired manual eval: **0.8569**. Zero-shot ASR: **0.8089**;
  fresh paired manual zero-shot: **0.8039**. Absolute ASR gain: **0.0308**.
- MB10 won internal validation and was used for the custom-template sweep.
  Custom reflection variants at MB5 have not run. The notebook explains the
  selection detour, repeated-evaluation differences and limitations.
- Research next steps: MB5 variants, question rotation, then merge ablation.
- Local preservation: branch `codex/qwen3asr-mm-gepa-test`, commit `3220e59`.
  It was not pushed at handoff. Recheck refs/status rather than assuming the
  current checkout is that branch. The original workspace had unrelated changes.

**Dataset and error follow-ups:** see sections 7–8 below for the new transcript
builder, common transcription failures, manual/ASR pairing and blank-row audit.

### 2.3 Earlier exploratory attempts — historical pointers only

Earlier `dspy_gepa_suite_luna_none_20260917*` folders, incomplete/retry suites,
generic-seed `outputs/dspy_gepa/train_manual` and other non-author-seeded runs are
not the identified paper-table sources. Inspect them only for a history-specific
task. Not every directory is a completed scientific experiment.

Other prompt investigations include `train_*_generalizable*`,
`train_gpt4o_context_*_mb10_500_seed0` and evaluations named
`generalizable_*` or `generalization_three_variants_*` under
`outputs/prompt_evaluation/`. Some precede the current MM experiment; do not
date them from the current discussion. Their status needs review if revisited.
`experiments/gepa_cross_modality_qwk/history.py` lists several historical sources.

## 3. Early standalone GEPA and longer searches

- Code: `scripts/optimize_roars_prompt_gepa.py` (custom adapter, separate from DSPy).
- Outputs: `outputs/gepa/`, including `train_qwen3tts_parakeet_long_seed*`.
- Evaluation: `outputs/prompt_evaluation/gepa_qwen_long_seed1_paired/`.
- Start: root README's standalone-GEPA section and the chosen run's manifest/summary.
- Status: historical alternatives. The **0.7593** Parakeet result belongs to the
  separate long seed-1 experiment, not the paper's 0.7195 result.

## 4. Cross-modality QWK experiment

- Start: [experiment README](../experiments/gepa_cross_modality_qwk/README.md)
  and [results report](../outputs/gepa_cross_modality_qwk/report.md).
- Code: `experiments/gepa_cross_modality_qwk/`; outputs: `outputs/gepa_cross_modality_qwk/`.
- Purpose: compare new manual/context/Qwen-source prompts and a selected median
  across six transcript datasets, with two search passes and metered API usage.
- Status: documented exploratory follow-up. It changes several settings, including
  inference effort; it does not isolate reflection-template effects.
- Use the report's corrected fixed-prompt columns and saved selection locks.
  Earlier per-dataset maxima were removed as misleading comparisons. The report
  also notes same-story/student overlap and lack of independent passage generalization.
- The historical manual/ASR membership caveat in section 2 also applies here.

## 5. Sampled-rubric generation

- Start: [experiment README](../experiments/sampled_rubric_try/README.md).
- Code: `experiments/sampled_rubric_try/generate_sampled_rubric.py`.
- Evidence: its `final_generation/` and `evaluation/` subfolders.
- Purpose: author zero-shot rubric updated sequentially using sampled graded
  training answers, then scored across eval modalities.
- Status: separate exploratory approach, not the main paper pipeline.
  `abandoned_runs/` contains older attempts, not the final result.

## 6. Qwen as the grading model

- Code: `scripts/run_qwen_dspy_gepa_suite.sh`.
- Outputs: `outputs/dspy_gepa_qwen38_27b*` and their manifests/summaries.
- Purpose: use a Qwen-hosted model for grading/reflection, rather than Luna/Sol.
- Status: exploratory; completion varies by condition. Check artifacts before
  describing a run as complete. Do not confuse Qwen judge results with the
  Qwen3-ASR transcript source or launch endpoint-dependent suites automatically.

## 7. Transcript failures, question-level errors and blank-row audits

- Evidence: `outputs/analysis/gepa_review_20261020/` and
  [training transcript audit](../outputs/analysis/train_transcript_audit.md).
- Key files: `qwk_excluding_common_15.json`, `extreme_error_matrix.json`,
  `qwen_remaining_diagnostics.json`, `qwen3asr_mm_transcript_audit.json`,
  `qwen3asr_mm_full_recoverability_review.json`.
- Purpose: distinguish transcript information loss, scoring-boundary disagreement
  and sample-membership differences. These analyses primarily reuse saved predictions.
- Findings: excluding 15/341 common severe transcript failures improved old ASR
  scores substantially. The previously quoted ~68% mean gap reduction uses
  unmatched manual/ASR samples and needs rechecking, not repeating as a corrected estimate.
- New MM text review found answer content recovered in 14/15 of those cases.
  Text review is not audio verification. Some transcription problems remain.
- Manual MB5 errors: 29/52 disagreements came from the treetops/flood question.
  Similar responses have inconsistent human labels; review, do not silently relabel.
- Manual train/eval: 714/354 rows. Main ASR train/eval: 640/341 rows.
  Differences are 74/13 originally blank manual answers; Whisper lacks one more
  row in each split. Blank ASR outputs for nonblank responses were retained.
- The latest MM notebook has the consolidated current interpretation and examples.
  The older paper table's full common-row recalculation remains pending.

## 8. Reusable Qwen3-ASR MM dataset

- Start: [split documentation](qwen3asr_mm_split.md).
- Builder: `scripts/build_qwen3asr_mm_split.py`; dataset commit: `516b04e`.
- Reads the comparison CSV's new Qwen3-ASR MM transcript column; preserves the
  established 640/341 split, question membership, order and labels.
- Outputs: `train_qwen3tts_qwen3asr_mm.jsonl` and
  `eval_qwen3tts_qwen3asr_mm.jsonl` under both `data/roars/` and `data/roars_v2/`.
- The later `scripts/build_paired_manual_eval.py` selects matching manual eval
  rows only. It did not build the ASR train/eval dataset.
- Original comparison CSV and some manual/historical inputs are local/external
  prerequisites, not guaranteed to be present in a clean checkout.

## Maintaining this map

Add a concise entry or update the existing family when an experiment completes.
Keep commands, detailed results and settings in that experiment's README, with
links to exact manifests. Do not duplicate every log or classify an unknown run
as failed/obsolete without evidence. Update uncertain entries only as revisited.
