# Paper DSPy-GEPA experiment

## Purpose

This experiment optimized one DSPy-GEPA grading program per transcript condition, starting from the author's three-class zero-shot scoring instruction. It then evaluated the resulting programs across transcript conditions. The September 18 run covers manual, GPT-4o context, GPT-4o no-prompt, Parakeet and Qwen3-ASR transcripts; the September 20 extension adds Whisper.

These are modality-trained prompts, not one universal winning prompt.

## Recorded settings

- Task/judge model: `gpt-5.6-luna`, reasoning `none`
- Reflection model: `gpt-5.6-sol`, reasoning `medium`
- Seed instruction: `author_zero_shot`
- Random seed: `0`
- GEPA budget: `2,000` metric calls per optimization
- Reflection minibatch: `3`
- Candidate selection: GEPA ordinal utility
- Reported external metric: quadratic weighted kappa (QWK)
- September 18 evaluation temperature: unset (`null` in the saved summary)
- September 20 Whisper evaluations: temperature `0`

## Saved optimization runs

```text
outputs/dspy_gepa/
├── train_manual_author_zero_shot_seed/
├── train_gpt4o_context_author_zero_shot_seed/
├── train_gpt4o_no_prompt_author_zero_shot_seed/
├── train_qwen3tts_parakeet_author_zero_shot_seed/
├── train_qwen3tts_qwen3asr_author_zero_shot_seed/
└── train_whisper_author_zero_shot_seed/
```

Each directory is kept as a complete historical run. The top-level files explain the inputs, split, prompt and score. The nested `gepa_run/` directory is the detailed optimization trace: generated task/iteration programs, run log, candidates, candidate tree and serialized GEPA state.

### Quick lookup inside an optimization folder

- Open **`optimized_instruction.txt`** to see the final human-readable prompt GEPA produced.
- Open **`summary.json`** to see that run's settings and internal optimization/validation result.
- Open **`optimized_program.json`** for the complete serialized DSPy program that was evaluated.

For a quick understanding, start with `summary.json` and `optimized_instruction.txt`. Only inspect `gepa_run/` when auditing exactly how the optimization developed. The reported external paper scores are stored separately under `outputs/prompt_evaluation/`, as described next.

## Saved evaluation runs

```text
outputs/prompt_evaluation/
├── dspy_gepa_suite_luna_none_20260918T005324Z/
├── dspy_gepa_whisper_five_eval_luna_none_temp0_20260920T163341Z/
├── dspy_gepa_five_prompts_whisper_eval_luna_none_temp0_20260920T164022Z/
└── dspy_gepa_manual_author_whisper_eval_luna_none_temp0_20260920T165331Z/
```

**Main completed paper table:** `dspy_gepa_suite_luna_none_20260918T005324Z/comparison_normalized.md`. This is the easiest single file to open because it combines the original September results with the later Whisper additions and uses readable row and column names.

- **`dspy_gepa_suite_luna_none_20260918T005324Z/`** — the original September 18 evaluation. Five prompts were optimized separately using manual, GPT-4o context, GPT-4o no-prompt, Parakeet and Qwen3-ASR training data. All five prompts, plus the author zero-shot baseline, were then tested on each of the five held-out evaluation datasets. `comparison.md` contains the original five-dataset results, `comparison_normalized.md` contains the completed paper table with Whisper, `summary.json` records the original run settings and scores, and the transcript-named subfolders contain per-example predictions.

- **`dspy_gepa_whisper_five_eval_luna_none_temp0_20260920T163341Z/`** — the prompt trained on **Whisper transcripts** evaluated on the five original transcript sets: manual, GPT-4o context, GPT-4o no-prompt, Parakeet and Qwen3-ASR. Here, `five_eval` means five evaluation datasets; it does not mean five trained prompts. Read `comparison.md` for the five Whisper-trained-prompt scores and `summary.json` for the complete configuration.

- **`dspy_gepa_five_prompts_whisper_eval_luna_none_temp0_20260920T164022Z/`** — five trained prompts evaluated on the **Whisper transcript set**. The five are GPT-4o context-trained, GPT-4o no-prompt-trained, Parakeet-trained, Qwen3-ASR-trained and Whisper-trained. This run does not contain the manual-trained prompt or author baseline. Read `comparison.md` for the five scores and the `whisper/` subfolder for their per-example predictions.

- **`dspy_gepa_manual_author_whisper_eval_luna_none_temp0_20260920T165331Z/`** — the author zero-shot baseline and manual-trained GEPA prompt evaluated on the **Whisper transcript set**. This supplies the two Whisper-row results missing from the preceding five-prompt run. Read `comparison.md` for the two scores and `whisper/` for their per-example predictions.

Together, the final three directories add the Whisper-trained prompt column and complete the Whisper evaluation row. In every directory, `comparison.md` is the easiest result file to read, `comparison.csv` is its spreadsheet form, and `summary.json` records the configuration and aggregate results.

## Historical paper-facing results

The table below reproduces `significance.md`. Each GEPA cell shows external-evaluation QWK and its raw one-sided paired-bootstrap p-value versus the author zero-shot baseline in the same row.

- **Main completed score table:** [`comparison_normalized.md`](../../outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/comparison_normalized.md)
- **Original September table before the Whisper additions:** [`comparison.md`](../../outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/comparison.md)
- **Statistical-significance results:** [`significance.md`](../../outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/significance.md) (`significance.json` and `significance.csv` contain the complete machine-readable results)

| Evaluation condition | Author zero-shot | Manual | GPT-4o context | GPT-4o no prompt | Parakeet | Qwen3-ASR | Whisper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Manual/original | 0.8415 | 0.8698* (p=0.0221) | 0.8813* (p=0.0155) | 0.8516 (p=0.3322) | 0.8336 (p=0.6312) | 0.8342 (p=0.6057) | 0.8323 (p=0.7153) |
| GPT-4o context | 0.6957 | 0.7338* (p=0.0185) | 0.7028 (p=0.3670) | 0.7070 (p=0.3214) | 0.7064 (p=0.2772) | 0.6980 (p=0.4462) | 0.7183 (p=0.2423) |
| GPT-4o no prompt | 0.6731 | 0.7158* (p=0.0027) | 0.6570 (p=0.7366) | 0.7061 (p=0.0856) | 0.6539 (p=0.8129) | 0.6803 (p=0.3550) | 0.6872 (p=0.3326) |
| Qwen3TTS to Parakeet | 0.6876 | 0.7003 (p=0.2448) | 0.6918 (p=0.4176) | 0.6944 (p=0.3710) | 0.7195* (p=0.0484) | 0.7112 (p=0.1176) | 0.7023 (p=0.1848) |
| Qwen3TTS to Qwen3-ASR | 0.6723 | 0.6829 (p=0.3095) | 0.6675 (p=0.5516) | 0.6604 (p=0.6788) | 0.6950 (p=0.1333) | 0.6792 (p=0.3643) | 0.7016 (p=0.2334) |
| Whisper large-v3 | 0.6799 | 0.7027 (p=0.1422) | 0.6890 (p=0.3582) | 0.6919 (p=0.3265) | 0.6964 (p=0.2257) | 0.6782 (p=0.5244) | 0.7069 (p=0.2596) |

`*` Raw one-sided paired-bootstrap p < 0.05 versus author zero-shot in the same row. Holm-adjusted values across all 36 comparisons are stored in `significance.csv` and `significance.json`.

## Comparability caveat

The historical manual evaluation has 354 rows, the main ASR evaluations have 341, and the Whisper evaluation has 340. The 13 additional manual rows are originally blank target-0 answers.

## Reproduction commands

These are the historical commands. They make paid API calls and send the selected transcript data to the configured model provider. For an actual reproduction, change every `--output-dir` to a new empty directory so the saved historical evidence is not overwritten.

### 1. Train one GEPA prompt for each transcript condition

Each optimization starts from the author zero-shot prompt and uses the same recorded defaults; only the training dataset and output directory change.

**Train the manual-transcript prompt.**

```bash
python scripts/optimize_roars_prompt_dspy_gepa.py --input data/roars/train.jsonl --output-dir outputs/dspy_gepa/train_manual_author_zero_shot_seed --seed-prompt author_zero_shot --confirm-external-data
```

**Train the GPT-4o context-transcript prompt.**

```bash
python scripts/optimize_roars_prompt_dspy_gepa.py --input data/roars/train_gpt4o_context.jsonl --output-dir outputs/dspy_gepa/train_gpt4o_context_author_zero_shot_seed --seed-prompt author_zero_shot --confirm-external-data
```

**Train the GPT-4o no-prompt-transcript prompt.**

```bash
python scripts/optimize_roars_prompt_dspy_gepa.py --input data/roars/train_gpt4o_no_prompt.jsonl --output-dir outputs/dspy_gepa/train_gpt4o_no_prompt_author_zero_shot_seed --seed-prompt author_zero_shot --confirm-external-data
```

**Train the Parakeet-transcript prompt.**

```bash
python scripts/optimize_roars_prompt_dspy_gepa.py --input data/roars/train_qwen3tts_parakeet.jsonl --output-dir outputs/dspy_gepa/train_qwen3tts_parakeet_author_zero_shot_seed --seed-prompt author_zero_shot --confirm-external-data
```

**Train the Qwen3-ASR-transcript prompt.**

```bash
python scripts/optimize_roars_prompt_dspy_gepa.py --input data/roars/train_qwen3tts_qwen3asr.jsonl --output-dir outputs/dspy_gepa/train_qwen3tts_qwen3asr_author_zero_shot_seed --seed-prompt author_zero_shot --confirm-external-data
```

**Train the Whisper-transcript prompt.**

```bash
python scripts/optimize_roars_prompt_dspy_gepa.py --input data/roars_v2/train_whisper.jsonl --output-dir outputs/dspy_gepa/train_whisper_author_zero_shot_seed --seed-prompt author_zero_shot --confirm-external-data
```

**Important outputs from Step 1:** Inside each command's `--output-dir`, open `summary.json` for the internal optimization result and `optimized_instruction.txt` for the final prompt GEPA produced.

### 2. Run the original September 18 cross-transcript evaluation

**Run all six graders—the author zero-shot baseline plus five separately optimized prompts—on each of the five held-out datasets: manual, GPT-4o context, GPT-4o no-prompt, Parakeet and Qwen3-ASR.**

```bash
python scripts/evaluate_dspy_gepa_suite.py \
  --model gpt-5.6-luna \
  --reasoning none \
  --include-author-zero-shot \
  --max-workers 40 \
  --output-dir outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z \
  --confirm-external-data
```

The historical `summary.json` records temperature as unset (`null`); the current evaluator explicitly uses `0`. This does not change the saved reported results.

**Important output from Step 2:** `outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/comparison.md` contains the original September evaluation table. The same directory's `summary.json` contains the machine-readable scores and settings.

### 3. Add the Whisper-trained prompt column

**Evaluate the Whisper-trained GEPA prompt on the five original evaluation transcript sets.**

```bash
python scripts/evaluate_dspy_gepa_suite.py \
  --model gpt-5.6-luna --reasoning none --temperature 0 --max-workers 12 \
  --output-dir outputs/prompt_evaluation/dspy_gepa_whisper_five_eval_luna_none_temp0_20260920T163341Z \
  --program gepa_whisper=outputs/dspy_gepa/train_whisper_author_zero_shot_seed/optimized_program.json \
  --dataset manual_original=data/roars_v2/eval_original.jsonl \
  --dataset gpt4o_context=data/roars_v2/eval_gpt4o_context.jsonl \
  --dataset gpt4o_no_prompt=data/roars_v2/eval_gpt4o_no_prompt.jsonl \
  --dataset qwen3tts_parakeet=data/roars_v2/eval_qwen3tts_parakeet.jsonl \
  --dataset qwen3tts_qwen3asr=data/roars_v2/eval_qwen3tts_qwen3asr.jsonl \
  --confirm-external-data
```

**Important output from Step 3:** `outputs/prompt_evaluation/dspy_gepa_whisper_five_eval_luna_none_temp0_20260920T163341Z/comparison.md` contains the Whisper-trained prompt's scores on the five original evaluation datasets.

### 4. Add five prompt results to the Whisper evaluation row

**Evaluate the GPT-4o context, GPT-4o no-prompt, Parakeet, Qwen3-ASR and Whisper-trained prompts on Whisper transcripts.**

```bash
python scripts/evaluate_dspy_gepa_suite.py \
  --model gpt-5.6-luna --reasoning none --temperature 0 --max-workers 12 \
  --output-dir outputs/prompt_evaluation/dspy_gepa_five_prompts_whisper_eval_luna_none_temp0_20260920T164022Z \
  --program gepa_gpt4o_context=outputs/dspy_gepa/train_gpt4o_context_author_zero_shot_seed/optimized_program.json \
  --program gepa_gpt4o_no_prompt=outputs/dspy_gepa/train_gpt4o_no_prompt_author_zero_shot_seed/optimized_program.json \
  --program gepa_qwen3tts_parakeet=outputs/dspy_gepa/train_qwen3tts_parakeet_author_zero_shot_seed/optimized_program.json \
  --program gepa_qwen3tts_qwen3asr=outputs/dspy_gepa/train_qwen3tts_qwen3asr_author_zero_shot_seed/optimized_program.json \
  --program gepa_whisper=outputs/dspy_gepa/train_whisper_author_zero_shot_seed/optimized_program.json \
  --dataset whisper=data/roars_v2/eval_whisper.jsonl \
  --confirm-external-data
```

**Important output from Step 4:** `outputs/prompt_evaluation/dspy_gepa_five_prompts_whisper_eval_luna_none_temp0_20260920T164022Z/comparison.md` contains these five prompt scores on Whisper transcripts.

### 5. Complete the Whisper evaluation row

**Evaluate the author zero-shot baseline and manual-trained GEPA prompt on Whisper transcripts.**

```bash
python scripts/evaluate_dspy_gepa_suite.py \
  --model gpt-5.6-luna --reasoning none --temperature 0 --max-workers 12 \
  --output-dir outputs/prompt_evaluation/dspy_gepa_manual_author_whisper_eval_luna_none_temp0_20260920T165331Z \
  --include-author-zero-shot \
  --program gepa_manual=outputs/dspy_gepa/train_manual_author_zero_shot_seed/optimized_program.json \
  --dataset whisper=data/roars_v2/eval_whisper.jsonl \
  --confirm-external-data
```

**Important output from Step 5:** `outputs/prompt_evaluation/dspy_gepa_manual_author_whisper_eval_luna_none_temp0_20260920T165331Z/comparison.md` contains the two final Whisper-row scores.

**Main completed table after Steps 2–5:** `outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/comparison_normalized.md` contains the complete paper-facing table in one file.

Model-provider nondeterminism may prevent a new run from producing byte-for-byte identical outputs.

### 6. Recalculate statistical significance

**Run the paired bootstrap significance calculation using the saved per-example predictions from Steps 2–5. This is offline and makes no LLM calls.**

```bash
python scripts/analyze_dspy_gepa_significance.py \
  --output-dir outputs/prompt_evaluation/significance_reproduction
```

**Important outputs from Step 6:** `significance.md` is the readable summary, while `significance.json` and `significance.csv` contain all 36 prompt-versus-baseline comparisons. The saved historical result is `outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/significance.md`; a new reproduction using the command above is written under `outputs/prompt_evaluation/significance_reproduction/`.

## Offline checks

```bash
conda run -n roars-judge env PYTHONPATH=src \
  python -m unittest discover -s tests -v
```

These unit tests are offline and make no LLM calls.
