# Configurable paper V3 DSPy-GEPA experiment

## Purpose

V3 runs the paper's DSPy-GEPA configuration on a supplied dataset without
building or transforming that dataset. The transcript modalities are not
hard-coded. Before the paid run, the user selects:

- which supplied train splits receive their own transcript-specific GEPA prompt;
- which supplied eval splits are scored by the author zero-shot baseline and
  every trained V3 prompt.

This supports training on a subset of modalities and using the remaining
modalities for evaluation. A modality may also be selected for both training
and evaluation when an external eval split exists.

## Current state

The runner, validation, logging, evaluation and offline significance workflow
are ready. The dataset paths and modality selections are intentionally not yet
configured. No V3 optimization or evaluation has run.

Before execution, update [`conditions.tsv`](conditions.tsv) with the exact
filenames and selections supplied by the user, then run the free preflight.

## Condition configuration

`conditions.tsv` has five tab-separated fields:

| Field | Meaning |
|---|---|
| `condition` | Stable lowercase identifier used in output paths and table columns |
| `train_file` | Train JSONL path relative to the data root, or `-` when unused |
| `eval_file` | Eval JSONL path relative to the data root, or `-` when unused |
| `train_gepa` | `yes` to optimize a condition-specific GEPA prompt |
| `evaluate` | `yes` to include that condition as an external evaluation row |

Only conditions with `train_gepa=yes` create GEPA prompts. Only conditions with
`evaluate=yes` become evaluation datasets. The number and names of conditions
may vary; V3 does not require six modalities or matching transcript sources.

## Recorded model and optimization settings

These match the completed matched-354 V1 runner:

- Task/judge model: `gpt-5.6-luna`, reasoning `none`, temperature `0`
- Reflection model: `gpt-5.6-sol`, reasoning `medium`
- Seed instruction: `author_zero_shot`
- Random seed: `0`
- GEPA budget: `2,000` metric calls per trained modality
- Reflection minibatch: `3`
- Internal validation: deterministic two-group split by default
- Workers: `12` by default
- External baseline: author zero-shot
- Reported external metric: quadratic weighted kappa (QWK)
- Significance: one-sided paired student-cluster bootstrap, 10,000 iterations,
  plus Holm adjustment over the actual number of V3 comparisons

The defaults may be overridden only deliberately with the environment variables
documented in `scripts/run_paper_v3.sh`. Any override used for a real run must be
recorded in this README.

## Input requirements and free preflight

The supplied JSONL files are treated as authoritative inputs. There is no V3
dataset builder. Each selected file must be nonempty and each row must contain:

- `user`: the complete scoring input;
- `target`: integer label `0`, `1` or `2`;
- `student`: nonempty student identifier used for clustered significance;
- `group_key`: nonempty question/group identifier.

The preflight validates the config, paths, JSON, labels, duplicate
student/question keys, and train/eval overlap within each condition. It records
row counts, label counts and SHA-256 hashes in an input manifest. It does not
make external model calls.

After placing the supplied dataset in its final directory, run:

```bash
bash scripts/run_paper_v3.sh \
  --data-root /path/to/supplied/dataset \
  --config experiments/paper_dspy_gepa_v3/conditions.tsv \
  --preflight-only
```

The user should review the printed training and evaluation condition lists
before authorizing any paid run.

## Paid run

After the filenames, selections and preflight manifest have been reviewed:

```bash
bash scripts/run_paper_v3.sh \
  --data-root /path/to/supplied/dataset \
  --config experiments/paper_dspy_gepa_v3/conditions.tsv
```

Optimization and evaluation transmit the configured transcript text to the
model provider and incur API charges. The runner does not retry failed
optimizations. It skips complete stages and stops on nonempty incomplete output
directories so an interruption cannot silently spend more credits.

## Outputs

```text
outputs/dspy_gepa/paper_v3/
├── input_manifest.json
└── <trained-condition>/
    ├── optimized_instruction.txt
    ├── optimized_program.json
    ├── summary.json
    └── gepa_run/

outputs/prompt_evaluation/paper_v3/
├── input_manifest.json
├── comparison.md
├── comparison.csv
├── summary.json
├── significance.md
├── significance.csv
├── significance.json
└── <evaluation-condition>/*_predictions.jsonl

outputs/run_logs/paper_v3/
├── <run-id>.log
├── <run-id>.status.json
├── <run-id>.plan.tsv
└── <run-id>.input_manifest.json
```

`summary.json` and each predictions file preserve parse failures from external
evaluation. The significance stage refuses to proceed if any prediction is
missing or unparseable and reports the exact evaluation condition, program and
row requiring inspection.

## Results

Not run. After completion, add the exact input filenames and hashes, final
command, run ID, QWK table, invalid-output count, significance result, caveats
and next step here. The saved artifacts above remain the authoritative record.
