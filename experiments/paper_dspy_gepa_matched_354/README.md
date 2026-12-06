# Matched 354-row DSPy-GEPA experiment

## Purpose

This experiment trains one DSPy-GEPA grading program for each ROARS transcript condition and evaluates every trained program across the same six transcript conditions:

- Manual transcript
- GPT-4o context transcript
- GPT-4o no-prompt transcript
- Parakeet transcript
- Qwen3-ASR transcript
- Whisper transcript

Every condition uses the same 714 training responses and 354 held-out evaluation responses. The final external evaluation is therefore one complete cross-transcript run rather than the separate Whisper additions used by the original September experiment.

These are transcript-condition-specific prompts, not one universal prompt.

## Recorded settings

- Task/judge model: `gpt-5.6-luna`, reasoning `none`, temperature `0`
- Reflection model: `gpt-5.6-sol`, reasoning `medium`
- Seed instruction: `author_zero_shot`
- Random seed: `0`
- GEPA budget: `2,000` metric calls per optimization
- Reflection minibatch: `3`
- Candidate selection: GEPA ordinal utility
- Reported external metric: quadratic weighted kappa (QWK)
- Significance: one-sided paired student-cluster bootstrap against author zero-shot, 10,000 iterations

## Data

### V2 correction

The completed `paper_matched_354_v1` run is not the intended replication for
the Qwen3-ASR condition. Its builder selected the newer
`Qwen3-ASR pretrained | new qwen3tts_xvec_full audio` column instead of the
historical paper-run transcripts. Consequently, the v1 Qwen evaluation row and
Qwen-trained prompt column must not be reported as replication results.

The corrected, offline-built datasets are under `data/roars_matched_354_v2/`.
They use the exact historical paper sources
`data/roars/train_qwen3tts_qwen3asr.jsonl` (640 rows) and
`data/roars/eval_qwen3tts_qwen3asr.jsonl` (341 rows), adding only the 74/13
original-blank responses needed for matched 714/354 membership. The other ten
dataset files are byte-identical copies of v1. See the v2 `manifest.json` for
source and output hashes. No paid v2 optimization or evaluation has run yet.

The historical v1 matched datasets are stored under `data/roars_matched_354/`;
v2 uses the same filenames under `data/roars_matched_354_v2/`:

```text
data/roars_matched_354/
├── train_manual.jsonl
├── train_gpt4o_context.jsonl
├── train_gpt4o_no_prompt.jsonl
├── train_parakeet.jsonl
├── train_qwen3asr.jsonl
├── train_whisper.jsonl
├── eval_manual.jsonl
├── eval_gpt4o_context.jsonl
├── eval_gpt4o_no_prompt.jsonl
├── eval_parakeet.jsonl
├── eval_qwen3asr.jsonl
├── eval_whisper.jsonl
└── manifest.json
```

All six conditions have identical student/story/question membership and ordering within each split. Original blank student responses remain target-0 examples. When an ASR system produced no transcript for a nonblank response, the transcript remains blank rather than being reconstructed; `transcript_status` distinguishes those cases.

`manifest.json` records source and output hashes, row and label counts, and transcript-status counts for each file.

## Saved V1 optimization runs

The six completed V1 GEPA optimizations are stored under:

```text
outputs/dspy_gepa/paper_matched_354_v1/
├── manual/
├── gpt4o_context/
├── gpt4o_no_prompt/
├── parakeet/
├── qwen3asr/
└── whisper/
```

Inside each optimization folder:

- **`optimized_instruction.txt`** is the final human-readable prompt GEPA produced.
- **`summary.json`** records the optimization settings and internal validation result.
- **`optimized_program.json`** is the complete serialized DSPy program used during external evaluation.
- **`gepa_run/`** contains the candidate history, run log, candidate tree and complete optimization trace.

For a quick review, open `optimized_instruction.txt` and `summary.json` first.

## Saved evaluation run

The complete external evaluation is stored in one directory:

```text
outputs/prompt_evaluation/paper_matched_354_v1/
├── comparison.md
├── comparison.csv
├── summary.json
├── significance.md
├── significance.csv
├── significance.json
├── manual_original/
├── gpt4o_context/
├── gpt4o_no_prompt/
├── qwen3tts_parakeet/
├── qwen3tts_qwen3asr/
└── whisper/
```

- **`comparison.md`** is the easiest external score table to read.
- **`summary.json`** contains the complete machine-readable configuration and aggregate scores.
- **`significance.md`** presents the full table with raw paired-bootstrap significance markers.
- **`significance.csv`** and **`significance.json`** contain all 36 GEPA-versus-baseline comparisons and Holm-adjusted p-values.
- The transcript-named directories contain the per-response saved predictions.

## Results

V1 completed successfully under run ID `20261129T041614Z` (exit code `0`).
It is a matched-row follow-up, but not a strict September replication because
the Qwen condition used the newer transcript source described above.

| Evaluation set | Author zero-shot | GEPA manual | GEPA GPT-4o context | GEPA GPT-4o no prompt | GEPA Parakeet | GEPA Qwen3-ASR | GEPA Whisper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Manual/original | 0.8482 | 0.8520 | 0.8731 | 0.8578 | 0.8830 | 0.8488 | 0.8753 |
| GPT-4o context | 0.7075 | 0.7252 | 0.7582 | 0.7940 | 0.7633 | 0.7327 | 0.7899 |
| GPT-4o no prompt | 0.6948 | 0.7116 | 0.7610 | 0.7251 | 0.7362 | 0.7271 | 0.7726 |
| Parakeet | 0.7171 | 0.7329 | 0.7441 | 0.7402 | 0.7491 | 0.7330 | 0.7461 |
| Newer Qwen3-ASR | 0.8381 | 0.8425 | 0.8688 | 0.8872 | 0.8763 | 0.8483 | 0.8863 |
| Whisper | 0.7176 | 0.7197 | 0.7471 | 0.7725 | 0.7235 | 0.7036 | 0.7950 |

The authoritative full-precision results remain `comparison.md`, `summary.json`
and `significance.md` in the evaluation directory. V2 contains corrected input
files using all historical September Qwen transcripts plus the original blank
responses, but no V2 GEPA optimization or external evaluation was run.

## Reproduction

### 1. Build the corrected v2 matched datasets

The corrected builder requires no external workbook because the exact historical
Qwen paper-run JSONL files are retained in the repository:

```bash
conda run -n roars-judge python scripts/build_roars_matched_354_v2.py
```

It refuses to write into a nonempty output directory, copies the five unaffected
conditions byte-for-byte from v1, and verifies exact historical Qwen transcript,
prompt and label membership before writing `data/roars_matched_354_v2/`.

### Historical v1 builder

From the repository root, provide the ROARS ASR master workbook:

```bash
conda run -n roars-judge python scripts/build_roars_matched_354.py \
  "/path/to/Synthetic_ROARS_ASR_Master.xlsx"
```

The builder validates all 1,068 response keys and labels before writing the twelve JSONL files and `manifest.json`. It refuses to overwrite a nonempty output directory unless `--overwrite` is supplied.

This command reproduces the v1 dataset construction, including its unintended
newer Qwen source. Do not use it for the corrected replication.

### 2. Reproduce the completed V1 optimization, evaluation and significance workflow

```bash
bash scripts/run_paper_matched_354.sh
```

This is the historical v1 runner and remains documented for provenance. It
targets `data/roars_matched_354/` and must not be used for v2. Prepare and review
a versioned v2 runner before any additional paid calls.

The runner validates every input row count, trains the six GEPA programs, evaluates the author zero-shot baseline and all six trained programs across all six evaluation datasets, then runs the offline significance analysis. Completed stages are skipped safely; a nonempty incomplete output directory stops the runner for inspection.

The complete terminal stream is saved under `outputs/run_logs/paper_matched_354_v1/`. Each invocation creates a timestamped combined stdout/stderr `.log` file and a `.status.json` file recording its current stage, start and end timestamps, exit code, and whether it completed, failed, or timed out. The entire command has a one-hour limit by default; override it only deliberately with `PAPER_MAX_RUNTIME_SECONDS`.

The runner never retries a failed optimization. A failed, interrupted, or timed-out stage leaves a nonempty output directory, causing the next invocation to stop for inspection rather than spend more API credits automatically.

To validate the dataset files without making API calls, run:

```bash
PAPER_PREFLIGHT_ONLY=1 bash scripts/run_paper_matched_354.sh
```

Optimization and evaluation make paid API calls and send the selected ROARS transcript text to the configured provider. Read the runner before executing it and ensure `OPENAI_API_KEY` is configured. Use new versioned output roots for any later independent rerun rather than overwriting `paper_matched_354_v1`.
