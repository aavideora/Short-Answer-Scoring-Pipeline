# Running ROARS with a Qwen Endpoint

The scorer supports Hugging Face or any other OpenAI-compatible endpoint that
exposes `/v1/chat/completions`.

```bash
conda activate roars-judge

export HF_BASE_URL="https://your-endpoint.example/v1"
export HF_MODEL="your-model-or-deployment-name"
export HF_API_TOKEN="your-token"  # omit for public endpoints
```

Validate without making API calls:

```bash
./run.sh score \
  --run-name qwen36_27b_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage \
  --disable-thinking \
  --dry-run
```

Run or resume scoring:

```bash
./run.sh score \
  --run-name qwen36_27b_fewshot_passage_v1 \
  --prompt-mode few_shot \
  --context-mode passage \
  --disable-thinking
```

If the endpoint rejects `chat_template_kwargs`, rerun without
`--disable-thinking`.

Generate metrics, workbook, and Google Sheets payload:

```bash
RUN_NAME=qwen36_27b_fewshot_passage_v1 ./run.sh evaluate
RUN_NAME=qwen36_27b_fewshot_passage_v1 ./run.sh export
```

Outputs:

- `outputs/predictions/ROARS_llm_judged.csv`
- `outputs/eval/ROARS_llm_judge_metrics*.csv`
- `outputs/reports/ROARS_master_results.xlsx`
- `outputs/google_sheets/roars_google_sheets_payload.json`

The Google Sheets payload targets:

- `Results`, columns `A:P`
- `ROARS_per_class_results`, columns `A:I`

Rows should be upserted by `run_id` to avoid duplicate runs.
