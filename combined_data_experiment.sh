#!/bin/bash
set -e
export HF_HOME="/scratch/bhsw/sjhunjhunwala/.cache/huggingface"
mkdir -p "$HF_HOME"

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "${SCRIPT_DIR}/setup_gpu_env.sh"

mkdir -p logs outputs/eval_combined outputs/predictions outputs/reports

PORT=8000
HOST="127.0.0.1"

# Target evaluation models (All 5 requested models)
MODELS=( 
  "Qwen/Qwen3.8-27B"
  "Qwen/Qwen3.6-27B"
  "Qwen/Qwen3.5-27B"
  "Qwen/Qwen3-32B"
  "Qwen/Qwen2.5-32B"
)

PROMPT_MODES=("zero_shot" "few_shot")
CONTEXT_MODES=("full_story")

COMBINED_INPUT="outputs/converted/roars_and_celerai_combined.csv"
PREDICTIONS_OUTPUT="outputs/predictions/combined_llm_judged.csv"

for MODEL in "${MODELS[@]}"; do
  MODEL_TAG=$(echo "$MODEL" | sed 's/.*\///' | tr '[:upper:]' '[:lower:]' | tr '.' '_' | tr '-' '_')

  echo "=========================================================================="
  echo " Launching vLLM Server on H200 GPU for: $MODEL (Combined Dataset)"
  echo "=========================================================================="

  EXTRA_VLLM_FLAGS=""
  EXTRA_SCORE_FLAGS=""

  if [[ "$MODEL" == *"-AWQ"* ]]; then
    EXTRA_VLLM_FLAGS="--quantization awq"
  fi

  if [[ "$MODEL" == *"Qwen3"* ]]; then
    EXTRA_SCORE_FLAGS="--disable-thinking"
  fi

  export VLLM_USE_V1=0

  vllm serve "$MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    --tensor-parallel-size 1 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.9 \
    $EXTRA_VLLM_FLAGS > "logs/vllm_${MODEL_TAG}_combined.log" 2>&1 &

  VLLM_PID=$!

  echo "Waiting for vLLM server initialization (PID: $VLLM_PID)..."
  MAX_RETRIES=180
  RETRY_COUNT=0
  until curl -s "http://${HOST}:${PORT}/v1/models" > /dev/null; do
    sleep 5
    RETRY_COUNT=$((RETRY_COUNT + 1))
    if [ $RETRY_COUNT -ge $MAX_RETRIES ]; then
      echo "ERROR: vLLM server failed to start for $MODEL."
      cat "logs/vllm_${MODEL_TAG}_combined.log"
      kill -9 $VLLM_PID || true
      exit 1
    fi
  done
  echo "vLLM server active!"

  export HF_BASE_URL="http://${HOST}:${PORT}/v1"
  export HF_MODEL="$MODEL"
  export HF_API_TOKEN="EMPTY"

  for P_MODE in "${PROMPT_MODES[@]}"; do
    for C_MODE in "${CONTEXT_MODES[@]}"; do

      RUN_NAME="${MODEL_TAG}_${P_MODE}_${C_MODE}_author_prompts"
      export RUN_NAME="$RUN_NAME"

      echo "----------------------------------------------------------------------"
      echo " Running: Model=$MODEL | Prompt=$P_MODE | Context=$C_MODE"
      echo " Run Name: $RUN_NAME"
      echo "----------------------------------------------------------------------"

      # Score using the combined dataset input (appends/updates predictions file)
      ./run.sh score \
        --input "$COMBINED_INPUT" \
        --output "$PREDICTIONS_OUTPUT" \
        --model "$MODEL" \
        --run-name "$RUN_NAME" \
        --prompt-mode "$P_MODE" \
        --context-mode "$C_MODE" \
        $EXTRA_SCORE_FLAGS

    done
  done

  echo "Stopping vLLM server for this model..."
  kill -9 $VLLM_PID || true
  pkill -u "$USER" -f "vllm.entrypoints" || true
  pkill -u "$USER" -f "EngineCore" || true

  echo "Waiting for GPU memory to clear..."
  sleep 60

done

echo "Evaluating metrics across all modalities for combined dataset..."
./run.sh evaluate \
  --input "$PREDICTIONS_OUTPUT" \
  --output-dir outputs/eval_combined

echo "Building combined master workbook..."
python -m roars_pipeline.export_workbook \
  --input-dir outputs/eval_combined \
  --output outputs/reports/combined_master_results.xlsx

echo "=========================================================================="
echo " ALL COMBINED EXPERIMENTS COMPLETED SUCCESSFULLY ON H200!"
echo "=========================================================================="
