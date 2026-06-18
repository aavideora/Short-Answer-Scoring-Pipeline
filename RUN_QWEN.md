# Running ROARS with a Qwen 3 endpoint

The scorer supports OpenAI-compatible endpoints, including Hugging Face endpoints
that expose `chat/completions`.

Activate the existing project environment first:

```bash
conda activate roars-judge
```

## Configuration

Set the endpoint and deployment/model identifier:

```bash
export HF_BASE_URL="https://your-endpoint.example/v1"
export HF_MODEL="your-model-or-deployment-name"
```

If the endpoint requires authentication:

```bash
export HF_API_TOKEN="your-token"
```

Public endpoints can omit `HF_API_TOKEN`.

## Validate before making requests

```bash
python llm_judge_scoring.py \
  --run-name qwen36_27b_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage \
  --disable-thinking \
  --dry-run
```

## Smoke test

This scores at most 10 pending rows and saves them in the normal combined results
file. Rerunning the same command resumes the unfinished run.

```bash
python llm_judge_scoring.py \
  --run-name qwen36_27b_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage \
  --disable-thinking \
  --limit 10
```

If the endpoint rejects `chat_template_kwargs`, rerun without
`--disable-thinking`. The prompts and parser still require a strict final label.

## Full run

```bash
python llm_judge_scoring.py \
  --run-name qwen36_27b_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage \
  --disable-thinking
```

Use a unique run name for every model/prompt/context combination. The scorer adds
two columns to `ROARS_llm_judged.csv`:

```text
llm_judge_2class_<run_name>
llm_judge_3class_<run_name>
```

## Generate written, spoken, and workbook results

```bash
python evaluate_llm_judge.py
python evaluate_llm_judge_by_modality.py
python evaluate_llm_judge_detailed.py
python evaluate_llm_judge_detailed_by_modality.py
python export_roars_workbook.py
python export_google_sheets_payload.py \
  --run-name qwen36_27b_fewshot_passage_v1
```

The local workbook is written to `ROARS_master_results.xlsx`.

The final source of record is the shared Google Sheet:

https://docs.google.com/spreadsheets/d/1jpwJNx-R6Gaa0J-FBx3fQzuDVzZM8moaB8Poj0CihIY/edit

The generated payload targets:

- `Results`, columns `A:P`
- `ROARS_per_class_results`, columns `A:I`

Rows must be upserted using `run_id` as the unique key. If a run ID already
exists, replace that row's values. Otherwise append a new row. This prevents
duplicate results when a run is resumed or recalculated.
