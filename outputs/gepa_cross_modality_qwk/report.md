# Cross-modality GEPA experiment

The training-only validation procedure selected **median**. It exceeded the strongest historical individual GEPA prompt on **1/6** datasets and the strongest of the three rerun previous prompts on **6/6**.

| Eval | N | Author, current | Best historical | Best previous, current | Manual | GPT-4o context | Qwen3ASR | Locked median | Primary minus historical |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| manual | 354 | 0.8508 | 0.8904 | 0.8748 | 0.8620 | 0.8694 | 0.8972 | 0.8753 | -0.0151 |
| gpt4o_context | 341 | 0.7054 | 0.7338 | 0.7251 | 0.7126 | 0.7476 | 0.7265 | 0.7358 | +0.0020 |
| gpt4o_no_prompt | 341 | 0.6792 | 0.7250 | 0.7147 | 0.6998 | 0.7299 | 0.7131 | 0.7237 | -0.0013 |
| parakeet | 341 | 0.6931 | 0.7593 | 0.7176 | 0.7015 | 0.7051 | 0.7181 | 0.7238 | -0.0355 |
| qwen3asr | 341 | 0.6722 | 0.7184 | 0.7004 | 0.6970 | 0.6970 | 0.7326 | 0.7106 | -0.0078 |
| whisper | 340 | 0.6807 | 0.7243 | 0.7168 | 0.7114 | 0.7311 | 0.7186 | 0.7177 | -0.0066 |

Among individual new prompts, qwen3asr had the highest observed six-dataset mean QWK (0.7510). That is a retrospective comparison. For prospective use the experiment selected median on the training panel. Its external mean was 0.7478, versus 0.6879 for the common first-pass rubric.

Historical best is the largest full-coverage score among the original six GEPA/Luna prompts, their v2 runs, the previous generalizability variants and the longer Parakeet GEPA run where available. Each dataset can have a different historical winner. The previous-current column takes the strongest of the original three source prompts rerun with the current API. The median vote is computed row by row. The CSV also includes the earlier author prompt at medium reasoning.

## Training and selection

Each requested source had a separate 800-metric-call DSPy GEPA search with Pareto selection, merge disabled, reflection minibatches of 12, seed 27 and 12 workers. Luna scored at reasoning none during search. Sol reflected at medium effort. The reflection pool was downsampled to equal counts of each label. Group holdouts were identical across all three transcript sources: roars||1||Q4, roars||1||Q8, roars||2||Q3.

GEPA used ordinal utility on 48 source validation rows. The top four candidates plus the seed were reranked by average QWK across 96 held-out training rows per source (32 per held-out question). For each source the winning prompt was also tested at low reasoning. The same panel selected between the three winners and their median vote.

All three first-pass searches retained the seed rubric, with macro QWK 0.8408. They disagreed on 0 of 288 validation transcripts.

In the second pass each modality started from its best first-pass revision. Luna scored at low effort. GEPA ran with a 400-call budget, seed 53, Pareto selection, natural class frequencies and minibatches of eight. Sol reflected at medium effort. For a target kappa of 0.84 the search rewarded a candidate's expected chance squared error times 0.16 minus its observed squared error. Averaged over the calibration distribution, the sign of that objective indicates whether QWK exceeds 0.84. The top three candidates plus the warm start were ranked by actual macro QWK on the original training validation panel.

The continuation compared these three source winners, their median and the original seed on 112 additional training answers per modality. Each answer was matched across the three transcripts and excluded if its student–question pair appeared in the first validation panel. Students can recur on other questions. Sol at low effort also graded 46 disagreement transcripts with the seed rubric. It qualified only with a macro gain of at least 0.003 and no modality loss above 0.02 versus the best simpler option. The strongest simpler option scored 0.9007, Sol scored 0.8952, and the selected procedure was median. Candidate decisions used training files only.

| Training source | Candidate | Reasoning | Dev macro QWK | Prompt | Config and all candidates |
|---|---:|---|---:|---|---|
| manual | 1 | low | 0.8607 | [Instruction](qwk_pass/manual/optimized_instruction.txt) | [Config](qwk_pass/manual/config.json) · [Pool](qwk_pass/manual/pool.json) · [Ranking](qwk_pass/manual/ranking.json) |
| gpt4o_context | 3 | low | 0.8661 | [Instruction](qwk_pass/gpt4o_context/optimized_instruction.txt) | [Config](qwk_pass/gpt4o_context/config.json) · [Pool](qwk_pass/gpt4o_context/pool.json) · [Ranking](qwk_pass/gpt4o_context/ranking.json) |
| qwen3asr | 1 | low | 0.8626 | [Instruction](qwk_pass/qwen3asr/optimized_instruction.txt) | [Config](qwk_pass/qwen3asr/config.json) · [Pool](qwk_pass/qwen3asr/pool.json) · [Ranking](qwk_pass/qwen3asr/ranking.json) |

The deployment recipe includes a deterministic zero for an empty student answer, the saved compiled DSPy program, and its selected Luna reasoning effort. The historical programs used their original scoring path with reasoning none. Repeated identical model requests were reused from the experiment cache.

## Cost

**$10.3045** in recorded token usage across 16,357 dispatches, including preflight and cache discounts. Unresolved charges were bounded by an additional $0.0000. The runner used the default service tier, disabled SDK retries and reserved an upper bound for every in-flight request. The dispatch ceiling was $18.50.

[Cost by stage](cost.json) · [Final training selection](qwk_pass/lock.json) · [Second-pass results](qwk_pass/results.json) · [First-pass results and baseline reruns](results.json) · [Comparison CSV](comparison.csv) · [Historical replay](historical.json) · [Previous GEPA/Luna scores by run](previous_luna_runs.json)

The evaluation covers four questions absent from the eight training questions, on the same two stories. All 131 manual evaluation students recur in the training set. For the two ASR training sources, 125 of 126 evaluation students recur. These data measure transfer to new questions and transcripts within the same stories. Generalization to new passages needs a separate benchmark. Prior analyses in this workspace had already inspected some evaluation examples. This experiment selected candidates using training files and ran the two-stage procedure once.

## Paired scoring changes

These counts compare the locked primary with the strongest contemporaneous prior prompt on each dataset. A severe miss changes a human 0 to a 2 or a human 2 to a 0.

| Eval | Prior source | Exact scores gained | Exact scores lost | Severe misses, prior | Severe misses, primary |
|---|---|---:|---:|---:|---:|
| manual | manual | 19 | 15 | 2 | 4 |
| gpt4o_context | manual | 21 | 13 | 16 | 18 |
| gpt4o_no_prompt | manual | 22 | 10 | 17 | 21 |
| parakeet | gpt4o_context | 10 | 12 | 26 | 21 |
| qwen3asr | manual | 15 | 13 | 20 | 21 |
| whisper | manual | 19 | 12 | 19 | 21 |

## Same answers across transcripts

For each ASR dataset, the comparison pairs the same student, question, and human score with the manual transcript. Counts reflect the frozen scorer on both inputs.

| ASR source | Matched | Manual correct, ASR underscored | Manual correct, ASR overscored | ASR correct, manual missed |
|---|---:|---:|---:|---:|
| gpt4o_context | 341 | 27 | 0 | 9 |
| gpt4o_no_prompt | 341 | 26 | 0 | 8 |
| parakeet | 341 | 24 | 4 | 12 |
| qwen3asr | 341 | 28 | 1 | 5 |
| whisper | 340 | 25 | 1 | 9 |

Mean QWK across the six evaluation sets was 0.7478 for the locked primary and 0.7585 for the best-per-dataset historical comparison. [Score transitions by human label](score_changes.json).

The strongest single prior prompt on the current rerun, by mean QWK, was manual at 0.7402. [Paired 95% intervals](paired_intervals.json) compare the primary to this fixed prompt using 5,000 student-level resamples within each dataset. The intervals are descriptive and unadjusted for selection or multiple comparisons.

The paired intervals included zero on 6 of six datasets. The archived author zero-shot run with Luna at medium reasoning averaged 0.7539. Improvements over the none-effort baselines combine reasoning and prompt changes.
