# Qwen3-ASR MM GEPA follow-up

## Purpose

This follow-up asks two practical questions for the Qwen3-ASR transcript condition:

1. Which GEPA reflection minibatch size performs best on held-out external evaluation?
2. Does changing the reflection prompt improve generalization over DSPy GEPA's native reflection prompt?

Here, **Qwen3-ASR is the source of the transcripts**. The grading/task model remained `gpt-5.6-luna`.

## Recorded settings

- Training set: `data/roars_v2/train_qwen3tts_qwen3asr_mm.jsonl`
- External evaluation: `data/roars_v2/eval_qwen3tts_qwen3asr_mm.jsonl`
- Task model: `gpt-5.6-luna`, reasoning `none`, temperature `0` for evaluation
- Reflection model: `gpt-5.6-sol`, reasoning `medium`
- Seed instruction: author zero-shot
- Seed: `0`
- Budget: `2,000` metric calls per optimization
- Selection during optimization: GEPA ordinal utility, with QWK recorded separately

The split construction and overlap checks are documented in [docs/qwen3asr_mm_split.md](../../docs/qwen3asr_mm_split.md).

## Stage 1: reflection minibatch size

Four independent optimizations used minibatches 3, 5, 10 and 20 with the native reflection prompt.

| Run | External QWK |
|---|---:|
| Author zero-shot baseline | 0.8089 |
| Minibatch 3 | 0.7925 |
| **Minibatch 5** | **0.8397** |
| Minibatch 10 | 0.8086 |
| Minibatch 20 | 0.7831 |

Minibatch 10 won by internal optimization criteria, but minibatch 5 performed best on the separate external evaluation. This distinction is important: the experiment did not select minibatch 5 from the internal GEPA score.

**Stage 1 files:**

- Input: `data/roars_v2/train_qwen3tts_qwen3asr_mm.jsonl`; held-out evaluation input: `data/roars_v2/eval_qwen3tts_qwen3asr_mm.jsonl`.
- Final prompts: [`mb3`](../../outputs/dspy_gepa/qwen3asr_mm_gepa_test/default_mb3/optimized_instruction.txt), [`mb5`](../../outputs/dspy_gepa/qwen3asr_mm_gepa_test/default_mb5/optimized_instruction.txt), [`mb10`](../../outputs/dspy_gepa/qwen3asr_mm_gepa_test/default_mb10/optimized_instruction.txt), and [`mb20`](../../outputs/dspy_gepa/qwen3asr_mm_gepa_test/default_mb20/optimized_instruction.txt).
- External results: [`comparison.md`](../../outputs/prompt_evaluation/qwen3asr_mm_gepa_test/minibatch/comparison.md) for the readable table and [`summary.json`](../../outputs/prompt_evaluation/qwen3asr_mm_gepa_test/minibatch/summary.json) for settings and machine-readable results.

## Stage 2: reflection prompt variants

The internally selected minibatch size, 10, was used to compare the native reflection prompt against three custom templates.

| Reflection prompt | External QWK |
|---|---:|
| **Native/default** | **0.8169** |
| Detailed generalization | 0.8105 |
| Light ASR guidance | 0.8127 |
| Detailed ASR guidance | 0.8123 |
| Repeated author zero-shot baseline | 0.8116 |

None of the custom reflection prompts beat the native prompt in this external evaluation.

**Stage 2 files:**

- Input: the same Qwen3-ASR MM training and held-out evaluation datasets used in Stage 1.
- Final prompts: [`native/default`](../../outputs/dspy_gepa/qwen3asr_mm_gepa_test/default_mb10/optimized_instruction.txt), [`detailed`](../../outputs/dspy_gepa/qwen3asr_mm_gepa_test/detailed_mb10/optimized_instruction.txt), [`light ASR`](../../outputs/dspy_gepa/qwen3asr_mm_gepa_test/light_asr_mb10/optimized_instruction.txt), and [`detailed ASR`](../../outputs/dspy_gepa/qwen3asr_mm_gepa_test/detailed_asr_mb10/optimized_instruction.txt).
- External results: [`comparison.md`](../../outputs/prompt_evaluation/qwen3asr_mm_gepa_test/reflection_prompt/comparison.md) for the readable table and [`summary.json`](../../outputs/prompt_evaluation/qwen3asr_mm_gepa_test/reflection_prompt/summary.json) for settings and machine-readable results.

## Paired manual-transcript check

The best externally evaluated program, minibatch 5, was also evaluated on paired manual transcripts for the same examples.

| Program | Manual transcripts | Qwen3-ASR transcripts |
|---|---:|---:|
| Author zero-shot | 0.8039 | 0.8089 |
| Minibatch-5 GEPA | **0.8569** | **0.8397** |

The Qwen3-ASR gain over the corresponding zero-shot baseline is `+0.0308` QWK. These are single-seed results and were not established as statistically significant.

The two paired-manual folders contain separate parts of this comparison:

- [`best_mb5_manual_paired/comparison.md`](../../outputs/prompt_evaluation/qwen3asr_mm_gepa_test/best_mb5_manual_paired/comparison.md) evaluates the Stage 1 minibatch-5 optimized prompt on the paired manual transcripts.
- [`author_zero_shot_manual_paired/comparison.md`](../../outputs/prompt_evaluation/qwen3asr_mm_gepa_test/author_zero_shot_manual_paired/comparison.md) evaluates the original author zero-shot baseline on those same paired manual transcripts.

Together, these two folders provide the two values in the table's **Manual transcripts** column. The Qwen3-ASR values come from the Stage 1 `minibatch/` evaluation.

## Saved artifacts

Successful complete optimization runs:

```text
outputs/dspy_gepa/qwen3asr_mm_gepa_test/
├── default_mb3/
├── default_mb5/
├── default_mb10/
├── default_mb20/
├── detailed_mb10/
├── light_asr_mb10/
└── detailed_asr_mb10/
```

Completed evaluations:

```text
outputs/prompt_evaluation/qwen3asr_mm_gepa_test/
├── minibatch/
├── reflection_prompt/
├── best_mb5_manual_paired/
└── author_zero_shot_manual_paired/
```

### Quick lookup: which files should I open first?

- **Inside an optimization folder under `outputs/dspy_gepa/`:** open `optimized_instruction.txt` first. This is the final human-readable grading prompt GEPA produced. Open `summary.json` when you also need that run's internal optimization/validation result.
- **Inside an evaluation folder under `outputs/prompt_evaluation/`:** open `comparison.md` first for the readable external score table, then `summary.json` for the exact settings and machine-readable results.

The optimization directories are deliberately retained whole. `manifest.json` and `summary.json` give the inputs, settings and aggregate scores; `seed_instruction.txt`, `optimized_instruction.txt` and `optimized_program.json` preserve the programs; `gepa_run/` preserves the full search evidence including task/iteration programs, logs, candidates, candidate tree and state.

Failed-network and cancelled/oversized attempts are not part of this clean repository.

## Commands

The historical orchestration script is:

```bash
bash scripts/run_qwen3asr_mm_gepa_test.sh
```

It runs the four minibatch optimizations, evaluates them, identifies the internal minibatch winner, runs the three reflection-template variants, and evaluates those variants. It skips already completed outputs and refuses to write into a non-empty incomplete output directory.

The paired manual evaluation datasets are constructed with:

```bash
python scripts/build_paired_manual_eval.py --help
```

Read the runner before executing it: optimization and evaluation make paid API calls. A genuine rerun should use new empty output directories rather than overwrite these saved historical runs.

## Limitations

- One optimization seed was used.
- Internal and external winners differed.
- The reflection-prompt comparison was performed only at minibatch 10.
- No significance claim is made for the QWK differences.
- The optimized instructions may encode details specific to this dataset and split.
