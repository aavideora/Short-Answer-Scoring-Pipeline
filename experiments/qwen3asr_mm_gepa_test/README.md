# Qwen3-ASR MM GEPA test

## Goal

Find the best GEPA reflection minibatch on the newest Qwen3-ASR MM data, then
compare the existing reflection prompts. Merge stays off; it is a later ablation.

Updated November 7, 2026. Seven optimization runs and both manual follow-ups are
complete. MB5 reflection variants, question rotation and merge ablation have not run.

## Dataset provenance and organization

Commit `516b04e` used `scripts/build_qwen3asr_mm_split.py` to build the new ASR
train/eval files from the comparison CSV. It preserved the original split and labels.
See [dataset documentation](../../docs/qwen3asr_mm_split.md).
`scripts/build_paired_manual_eval.py` came later: it only selects the 341 matching
manual eval responses, writing `data/roars_v2/eval_original_qwen3asr_mm_paired.jsonl`.

Keep reusable datasets in `data/roars_v2/`, shared code in `scripts/`, this notebook
under `experiments/`, and run artifacts under `outputs/`. Existing paths stay stable.
The proposed commit allowlist is [COMMIT_FILES.txt](COMMIT_FILES.txt). It excludes
row-level transcripts/predictions, GEPA cache/state, failed attempts and old slides.
Manual follow-ups require the locally supplied `data/roars_v2/eval_original.jsonl`;
the pairing helper can regenerate the derived manual subset. Original older-modality
files and their row-level audits are separate prerequisites for the historical checks.

## Setup

- Train: `data/roars_v2/train_qwen3tts_qwen3asr_mm.jsonl` (640 rows)
- Eval: `data/roars_v2/eval_qwen3tts_qwen3asr_mm.jsonl` (341 rows)
- Judge: `gpt-5.6-luna`, reasoning `none`
- Reflection: `gpt-5.6-sol`, reasoning `medium`
- Budget: 2,000 metric calls; seed 0; author zero-shot starting prompt
- Winner: highest internal GEPA validation score (QWK breaks a tie)
- Internal split: 488 update rows, 152 validation rows; held-out groups
  `roars||1||Q9` and `roars||2||Q8`.
- DSPy 3.3.0, GEPA pinned to 0.1.4. Optimization used unspecified task temperature;
  separate evaluation explicitly used temperature 0. Actual metric calls: 2,004–2,162.

## Runs

1. Default GEPA reflection prompt with minibatches 3, 5, 10, and 20.
2. Keep the winning minibatch and compare default, detailed, light + ASR, and
   detailed + ASR reflection prompts.
3. Evaluate each stage on the MM eval set, including one author zero-shot baseline.

Run or resume everything with:

```bash
bash scripts/run_qwen3asr_mm_gepa_test.sh
```

The script resumes completed stages by skipping them; incomplete folders require
inspection. It needs the optimizer/evaluator features for author zero-shot,
custom reflection templates and evaluation temperature included in the commit.

## Cost

Recorded cost across all seven optimization runs: **$11.43 USD**.

| Optimization run | Cost (USD, rounded) |
|---|---:|
| Native default, MB3 | $1.13 |
| Native default, MB5 | $1.12 |
| Native default, MB10 | $1.37 |
| Native default, MB20 | $1.85 |
| Detailed, MB10 | $1.52 |
| Light + ASR, MB10 | $2.06 |
| Detailed + ASR, MB10 | $2.39 |

Includes Luna judge calls and Sol reflection calls recorded by each optimizer
script, including internal validation and post-optimization validation checks.
The total sums the unrounded usage values ($11.43432538), so rounded rows may
not add to the displayed total. Source: each run's `summary.json`, adding
`task_lm_usage.provider_reported_cost_usd` and
`reflection_lm_usage.provider_reported_cost_usd`.

Excludes separate ASR evaluation passes, later manual evaluation runs,
failed/cancelled attempts, and Codex/chat usage. This is recorded model usage,
not a reconciled invoice total.

## Results

### Minibatch sweep (native GEPA prompt)

| Minibatch | GEPA val | Val QWK | Eval QWK |
|---:|---:|---:|---:|
| 3 | 0.9622 | 0.8947 | 0.7925 |
| 5 | 0.9490 | 0.8435 | **0.8397** |
| 10 | **0.9720** | **0.9175** | 0.8086 |
| 20 | 0.9605 | 0.8715 | 0.7831 |

Author zero-shot eval QWK: 0.8089. Minibatch 10 advanced because the selection
rule uses internal validation; minibatch 5 was best on the held-out questions.

### Reflection prompt sweep (minibatch 10)

| Reflection prompt | GEPA val | Val QWK | Eval QWK |
|---|---:|---:|---:|
| Native default | 0.9720 | 0.9175 | **0.8169** |
| Detailed | 0.9655 | 0.8983 | 0.8105 |
| Light + ASR | 0.9622 | 0.9149 | 0.8127 |
| Detailed + ASR | **0.9737** | **0.9284** | 0.8123 |

Author zero-shot eval QWK in this evaluation pass: 0.8116. Detailed + ASR won
internal validation, but native default won held-out QWK. The native optimized
prompt contains story-specific rules; all three custom templates stayed general.

The internal and evaluation winners disagree. This suggests testing sensitivity
to held-out questions, but does not establish the cause. MB5 is the best observed
evaluation result, not an independently confirmed optimum. These are single-seed
runs without significance testing. Seven optimizations cost ~$11.43, excluding
separate evaluation. The repeated MB10 and zero-shot evaluations also show variation.

### Best prompt: manual vs ASR

Native default GEPA with minibatch 5 scored 0.8569 QWK on the paired manual
responses and 0.8397 on Qwen3-ASR MM. The remaining ASR gap is 0.0172 QWK; the
ASR result retains 98.0% of the manual QWK.

On ASR, MB5 corrected 20 zero-shot errors and regressed 6 previously correct
predictions, a net gain of 14 correct judgments. No completed evaluation had invalid
outputs. All three custom reflection templates prohibit examples, names, story facts
and answer keys in the final instruction; they still see training examples during
optimization. Native MB5 includes explicit Lonely Giraffe facts. This was not a
controlled ablation of examples alone.

### Manual error analysis

Manual MB5 accuracy is 289/341 (84.75%). Of 52 label disagreements:

| Question | Disagreements |
|---|---:|
| What did Jack try to do with Lucy? | 5/88 |
| Where did the animals need to go for help? | 8/87 |
| When did Lucy reach the road? | 10/83 |
| Why climb to the treetops? | **29/83** |

Treetops accounts for 56% of disagreements, also a concern in the older analysis.
Outside treetops, all 23 disagreements are one-label errors. Across the full manual
set there is one extreme error: human 0, GEPA 2 for "to reach the tree branches".
Similar flooding answers sometimes have different human labels. These are possible
annotation inconsistencies, not adjudicated corrections. QWK is not accuracy:
1 minus QWK is not the proportion of incorrect predictions.

### Manual zero-shot benchmark (November 6)

Author zero-shot on the same 341 paired manual rows scored 0.8039 QWK
(Luna, reasoning none, temperature 0, no invalid outputs). Saved in
`outputs/prompt_evaluation/qwen3asr_mm_gepa_test/author_zero_shot_manual_paired`.
The existing ASR zero-shot score is 0.8089, slightly above this manual baseline.
There is therefore no positive zero-shot manual-to-ASR gap to report as a
percentage recovered. Report the absolute ASR GEPA gain of 0.0308 instead.
The same-prompt manual-to-ASR difference remains 0.0172 QWK.

| Paired evaluation, 341 responses | QWK |
|---|---:|
| Author zero-shot on manual | 0.8039 |
| Author zero-shot on Qwen3-ASR MM | 0.8089 |
| Native GEPA MB5 on Qwen3-ASR MM | 0.8397 |
| Same GEPA MB5 prompt on manual | 0.8569 |

The blue-number formula is `(GEPA_ASR - ZS_ASR) / (ZS_manual - ZS_ASR)`.
Here its denominator is negative: percentage recovered is N/A. The earlier 64%
claim mixed optimized manual performance with zero-shot ASR and must not be used
as isolated ASR-loss recovery.

Baseline discrepancy check: the earlier 0.8415 manual zero-shot result used
354 rows, including 13 blank manual answers correctly scored 0. Restricting its
saved predictions to the current paired 341 rows gives 0.8157. The new run gives
0.8039 on those same rows: 12 predictions changed (8 regressions, 4 improvements),
all by one label. Input contents and targets match the original data, whose hash
still matches the earlier manifest. No parsing failures or extreme errors occurred.
Both runs record Luna/no reasoning; the older manifest does not record temperature,
whereas the new run explicitly uses 0. The cause of the remaining run difference
is not established. The older 0.8582 baseline is internal training validation,
not external evaluation. These results do not establish a pipeline bug.

### Blank-row audit and older paper-table implications

Both `roars` and `roars_v2` have the following composition:

| Split | Manual rows | Main ASR rows | Difference |
|---|---:|---:|---|
| Train | 714 | 640 | 74 originally blank manual answers, all target 0 |
| Eval | 354 | 341 | 13 originally blank manual answers, all target 0 |

Whisper lacks one additional response in each split. Corresponding files between
the two directories are byte-identical; shared rows have matching labels.
Blank ASR outputs for nonblank manual answers were retained: Parakeet has 29
in training and 16 in evaluation. These differ from originally blank student answers.

The older paper-table manual/ASR gaps therefore compare different samples.
Old manual-trained GEPA changes from 0.8698 on 354 to 0.8496 on the matched 341.
Scores within each dataset remain valid, but cross-modality gaps and recovery
percentages need common-row recalculation. That full recalculation has not been done.

Earlier diagnostic context: excluding 15 common severe transcript failures raised
one Qwen-ASR result from 0.668 to 0.771. The previously quoted ~68% average gap
reduction used unmatched manual/ASR sets and needs rechecking. Exclusion was a
diagnostic, not a repaired-system result. Text-only review of the new MM transcripts
found answer content recovered in 14/15 of those cases, and mean utterance WER fell
from 0.1792 to 0.0698. Three additional fully correct answers outside those 15 had
blank Parakeet transcripts and predictions of 0 across the three reviewed prompts.

## Evidence locations and interrupted attempts

- Optimization artifacts: `outputs/dspy_gepa/qwen3asr_mm_gepa_test/`.
- Evaluation artifacts: `outputs/prompt_evaluation/qwen3asr_mm_gepa_test/`:
  `minibatch`, `reflection_prompt`, `best_mb5_manual_paired`,
  `author_zero_shot_manual_paired`.
- Each optimization preserves its manifest, seed/final instructions, compiled
  program, exact reflection template, summary, validation predictions and GEPA state.
- Older audits are separate work under `outputs/analysis/gepa_review_20261020/`
  and `outputs/analysis/train_transcript_audit.md`.
- Initial MB3 attempt failed sandbox DNS and was archived as
  `default_mb3.failed_network_20261105T2209Z`; approved restart succeeded.
- An oversized manual/ASR evaluation was cancelled and archived as
  `manual_vs_mm.cancelled_oversized`. Follow-ups ran only the requested single
  prompt on manual. Neither interrupted attempt produced scored results.
- The slides in `outputs/presentations/gepa_review/` predate the later zero-shot
  and blank-row audits. This notebook contains the current interpretation.

## Next

1. Test detailed, light + ASR and detailed + ASR reflection at **MB5**.
2. Rotate held-out question groups and review the treetops scoring boundary.
3. Run merge on/off as a later ablation.
4. Separately recalculate the older paper table on common evaluation IDs.
