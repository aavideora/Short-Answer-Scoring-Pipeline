# ROARS cross-modality GEPA experiment

The [results report](../../outputs/gepa_cross_modality_qwk/report.md) compares the frozen scoring procedure with earlier GEPA prompts across the six ROARS v2 evaluation datasets. The [reflection template](reflection.txt) is sent to Sol. The [seed rubric](seed.txt) is sent to the scoring model. The fitted instructions for each source are in the report.

## Reproduce

Run from the repository root with the ROARS data, previous evaluation artifacts, the existing reflection-template extension in `scripts/optimize_roars_prompt_dspy_gepa.py`, and the project’s OpenAI credentials available. The [environment manifest](../../outputs/gepa_cross_modality_qwk/environment.json) records the exact dependency hashes from the original working tree. These commands send training and evaluation items to the OpenAI Responses API. A fresh output directory starts a **new** API budget. Reuse the same directory to resume an interrupted experiment and retain its reservations and cached calls.

```bash
conda activate roars-judge
export ROARS_GEPA_OUTPUT_DIR="$PWD/outputs/gepa_cross_modality_qwk_replication"
bash experiments/gepa_cross_modality_qwk/launch.sh
bash experiments/gepa_cross_modality_qwk/launch_qwk.sh
python experiments/gepa_cross_modality_qwk/history.py
python experiments/gepa_cross_modality_qwk/report.py
```

The original run used Python 3.10.18, DSPy 3.3.0, GEPA 0.1.1, OpenAI 2.41.0, LiteLLM 1.101.0 and NumPy 2.2.6. Each output directory has one shared spending ledger with an $18.50 dispatch limit at the rates in `meter.py`. Both passes, retries, reflection, validation, adjudication, and external evaluation share it. The request cache and detailed search logs stay local.

## Search decisions

The judge has one DSPy predictor. The custom instruction proposer fills `<curr_param>` with that predictor’s current instruction and `<side_info>` with sampled task inputs, predictions and metric feedback. Sol proposes a complete replacement. GEPA scores the parent and proposal on the same reflection minibatch. A strict increase in total score advances the proposal to validation. The installed implementation samples parents from a frontier of candidates that did well on individual validation items. This can keep an edit useful for an unusual wrong answer available after another edit wins on average. [GEPA paper](https://arxiv.org/abs/2507.19457)

- **Parent and component selection.** Both passes kept per-instance Pareto selection to retain candidates with complementary strengths. DSPy also exposes current-best selection. There is one updatable component, so round-robin always selects the judge. GEPA's merge copies whole components from parent candidates. With one component this can only reproduce an existing instruction, so both passes disabled merge.
- **Sampling and budget.** The first pass balanced labels before epoch-shuffled sampling, used minibatches of 12 and allowed 800 metric calls per source. The continuation used natural label frequencies, minibatches of eight and 400 metric calls per source. Both validated accepted proposals on the same 48 source examples. A metric-call limit governs evaluations inside the optimizer. The separate dollar ledger also covers calls made outside GEPA.
- **Metric and inference.** The first pass used the repository’s squared-error utility. The continuation used a chance-adjusted score targeting QWK 0.84, started from the strongest generated revision for each source, and increased Luna's reasoning from none to low. Both used the same Sol reflection template and medium effort. Every scorer was ultimately compared by actual cross-modality QWK on training holdouts. These two configurations changed multiple settings together, so the experiment measures their joint performance.
- **Perfect scores and errors.** The installed optimizer skips reflection when all sampled scores equal 1. This can save work with the first metric. The continuation's normalized chance-adjusted score is generally below 1 even for correct answers, so that shortcut rarely applies. Search logs and candidate counts let the two runs be audited.

For scoring with the frozen procedure, use the source prompt(s), effort and model routing in `qwk_pass/lock.json`. Both new configurations assign zero to an empty student response. The `evaluate` function in `continue_qwk.py` implements the external scoring procedure. The supplied data are benchmark transcripts and human labels. The model only receives the formatted reading item at inference.
