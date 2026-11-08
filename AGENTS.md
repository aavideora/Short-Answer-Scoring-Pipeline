# Project guide for Codex

## Start here

This project studies LLM grading of children's reading-comprehension answers,
primarily ROARS, across manual and ASR transcripts. It also contains CelerAI
integration, transcription diagnostics and multiple prompt-optimization experiments.

1. Read [the experiment index](docs/EXPERIMENTS.md), then only the section and
   linked report relevant to the user's task. Do not rediscover every output folder.
2. Check the current branch and relevant Git changes before editing. A directory's
   presence does not establish that it is tracked, committed or part of the paper.
3. Use each experiment's README, manifests and saved predictions as evidence.
   Record uncertainty when an older run's purpose or settings are not established.

## Repository map

- `README.md`: broad setup, pipeline commands and historical result tables.
- `pipeline_quick_reference.md`: original scoring/evaluation/export workflow.
- `src/roars_pipeline/`: shared scoring, metrics, prompt definitions and exports.
- `scripts/`: shared runners, dataset builders and analysis helpers.
- `data/roars/`, `data/roars_v2/`: datasets reused across experiments.
- `experiments/`: experiment-specific code and notes.
- `outputs/`: results, optimized prompts, predictions and run artifacts.

Use the `roars-judge` Conda environment and the experiment's recorded dependencies.
Read commands before running them: scoring, optimization and some apparent smoke
tests make paid external API calls. Prefer offline analysis of saved predictions.

## Research distinctions

- A Qwen-ASR transcript source is different from a Qwen model used as the judge.
- Distinguish seed scoring instructions, reflection templates and optimized prompts.
- Internal training validation is different from external evaluation. Label both.
- GEPA ordinal utility, QWK and accuracy are different metrics.
- Compare transcript sources on matching student/question IDs and labels. Do not
  assume equal membership or that `v2` means a newly randomized or corrected split.
- Original blank answers and blank ASR outputs for nonblank answers are different.
- Preserve historical reported scores; label any corrected common-row analysis
  separately. Do not silently replace paper results or claim untested causation.

## Working agreements

- Preserve unrelated staged, unstaged and untracked work. Never stage everything
  indiscriminately. Do not reset, clean or delete old runs as routine housekeeping.
- Follow the user's authorization for API runs, commits and pushes. Approval to
  commit is not approval to push. Latest explicit instruction: no push without review.
- Use new output directories for new experiments and preserve completed artifacts.
- Keep reusable datasets separate from experiment output. Avoid duplicate copies
  of data or relocating historical paths without a concrete need and authorization.
- Update the relevant experiment README after completed work: purpose, settings,
  command, result, caveat and next step. Add/update its index entry when needed.
- Keep explanations and notes compact. The user wants an understandable research
  notebook, not a formal paper or an exhaustive inventory of abandoned attempts.

This is a navigation guide, not permission to resume an experiment. Recheck branch,
status and current user intent; do not assume chat history or previous approvals.
