#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"

python_cmd=(conda run -n roars-judge python)
data_root="data/roars_matched_354"
run_root="outputs/dspy_gepa/paper_matched_354_v1"
eval_root="outputs/prompt_evaluation/paper_matched_354_v1"
log_root="outputs/run_logs/paper_matched_354_v1"
workers="${GEPA_WORKERS:-12}"
max_runtime_seconds="${PAPER_MAX_RUNTIME_SECONDS:-3600}"
conditions=(manual gpt4o_context gpt4o_no_prompt parakeet qwen3asr whisper)

run_id="$(date -u +%Y%m%dT%H%M%SZ)"
log_file="${log_root}/${run_id}.log"
status_file="${log_root}/${run_id}.status.json"
started_at_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
current_stage="startup"
timed_out=0
deadline_epoch=$(( $(date +%s) + max_runtime_seconds ))

mkdir -p "${log_root}"
exec > >(tee -a "${log_file}") 2>&1

write_status() {
  local state="$1"
  local exit_code="$2"
  local ended_at_utc="${3:-}"
  local ended_at_json="null"
  local temp_file="${status_file}.tmp"
  if [[ -n "${ended_at_utc}" ]]; then
    ended_at_json="\"${ended_at_utc}\""
  fi
  cat > "${temp_file}" <<EOF
{
  "run_id": "${run_id}",
  "state": "${state}",
  "current_stage": "${current_stage}",
  "started_at_utc": "${started_at_utc}",
  "ended_at_utc": ${ended_at_json},
  "exit_code": ${exit_code},
  "max_runtime_seconds": ${max_runtime_seconds},
  "log_file": "${log_file}"
}
EOF
  mv "${temp_file}" "${status_file}"
}

finish_run() {
  local exit_code=$?
  local state="failed"
  local ended_at_utc
  ended_at_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

  if [[ "${timed_out}" == "1" || "${exit_code}" == "124" ]]; then
    state="timed_out"
    exit_code=124
  elif [[ "${exit_code}" == "0" ]]; then
    state="completed"
  fi
  write_status "${state}" "${exit_code}" "${ended_at_utc}"
  echo "Run state: ${state}; stage: ${current_stage}; exit code: ${exit_code}"
  echo "Combined stdout/stderr log: ${log_file}"
  echo "Run status: ${status_file}"
}

run_with_deadline() {
  local remaining_seconds
  local exit_code
  remaining_seconds=$(( deadline_epoch - $(date +%s) ))
  if (( remaining_seconds <= 0 )); then
    timed_out=1
    echo "ERROR: matched-354 run exceeded ${max_runtime_seconds} seconds before stage ${current_stage}." >&2
    return 124
  fi

  if python3 scripts/run_command_with_timeout.py \
    --timeout-seconds "${remaining_seconds}" -- "$@"; then
    return 0
  else
    exit_code=$?
    if [[ "${exit_code}" == "124" ]]; then
      timed_out=1
    fi
    return "${exit_code}"
  fi
}

trap finish_run EXIT
write_status "running" 0

echo "Run ID: ${run_id}"
echo "Started at: ${started_at_utc}"
echo "Maximum runtime: ${max_runtime_seconds} seconds"
echo "Combined stdout/stderr log: ${log_file}"

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

require_rows() {
  local path="$1"
  local expected="$2"
  local actual
  actual="$(wc -l < "${path}" | tr -d ' ')"
  if [[ "${actual}" != "${expected}" ]]; then
    echo "Unexpected row count for ${path}: ${actual}; expected ${expected}" >&2
    exit 1
  fi
}

require_file "${data_root}/manifest.json"
for condition in "${conditions[@]}"; do
  require_file "${data_root}/train_${condition}.jsonl"
  require_file "${data_root}/eval_${condition}.jsonl"
  require_rows "${data_root}/train_${condition}.jsonl" 714
  require_rows "${data_root}/eval_${condition}.jsonl" 354
done

if [[ "${PAPER_PREFLIGHT_ONLY:-0}" == "1" ]]; then
  current_stage="preflight"
  write_status "running" 0
  echo "Preflight passed: all six matched datasets contain 714 train and 354 eval rows."
  exit 0
fi

run_gepa() {
  local condition="$1"
  local output_dir="${run_root}/${condition}"

  current_stage="optimize_${condition}"
  write_status "running" 0

  if [[ -f "${output_dir}/summary.json" && -f "${output_dir}/optimized_program.json" ]]; then
    echo "Skipping completed optimization: ${condition}"
    return
  fi
  if [[ -d "${output_dir}" && -n "$(find "${output_dir}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Incomplete optimization output exists; inspect or move it: ${output_dir}" >&2
    exit 1
  fi

  run_with_deadline "${python_cmd[@]}" scripts/optimize_roars_prompt_dspy_gepa.py \
    --input "${data_root}/train_${condition}.jsonl" \
    --output-dir "${output_dir}" \
    --task-model gpt-5.6-luna \
    --task-reasoning none \
    --reflection-model gpt-5.6-sol \
    --reflection-reasoning medium \
    --reflection-minibatch-size 3 \
    --max-metric-calls 2000 \
    --max-workers "${workers}" \
    --seed 0 \
    --seed-prompt author_zero_shot \
    --confirm-external-data
}

for condition in "${conditions[@]}"; do
  run_gepa "${condition}"
done

current_stage="external_evaluation"
write_status "running" 0
if [[ -f "${eval_root}/summary.json" ]]; then
  echo "Skipping completed external evaluation"
elif [[ -d "${eval_root}" && -n "$(find "${eval_root}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Incomplete evaluation output exists; inspect or move it: ${eval_root}" >&2
  exit 1
else
  run_with_deadline "${python_cmd[@]}" scripts/evaluate_dspy_gepa_suite.py \
    --model gpt-5.6-luna \
    --reasoning none \
    --temperature 0 \
    --max-workers "${workers}" \
    --output-dir "${eval_root}" \
    --include-author-zero-shot \
    --program "gepa_manual=${run_root}/manual/optimized_program.json" \
    --program "gepa_gpt4o_context=${run_root}/gpt4o_context/optimized_program.json" \
    --program "gepa_gpt4o_no_prompt=${run_root}/gpt4o_no_prompt/optimized_program.json" \
    --program "gepa_qwen3tts_parakeet=${run_root}/parakeet/optimized_program.json" \
    --program "gepa_qwen3tts_qwen3asr=${run_root}/qwen3asr/optimized_program.json" \
    --program "gepa_whisper=${run_root}/whisper/optimized_program.json" \
    --dataset "manual_original=${data_root}/eval_manual.jsonl" \
    --dataset "gpt4o_context=${data_root}/eval_gpt4o_context.jsonl" \
    --dataset "gpt4o_no_prompt=${data_root}/eval_gpt4o_no_prompt.jsonl" \
    --dataset "qwen3tts_parakeet=${data_root}/eval_parakeet.jsonl" \
    --dataset "qwen3tts_qwen3asr=${data_root}/eval_qwen3asr.jsonl" \
    --dataset "whisper=${data_root}/eval_whisper.jsonl" \
    --confirm-external-data
fi

current_stage="significance"
write_status "running" 0
if [[ -f "${eval_root}/significance.json" ]]; then
  echo "Skipping completed significance analysis"
else
  run_with_deadline "${python_cmd[@]}" scripts/analyze_dspy_gepa_significance.py \
    --consolidated-dir "${eval_root}" \
    --output-dir "${eval_root}" \
    --iterations 10000 \
    --seed 0 \
    --full-table
fi

current_stage="complete"
write_status "running" 0
echo "Paper matched-354 experiment complete."
echo "Optimized prompts: ${run_root}/<condition>/optimized_instruction.txt"
echo "External results: ${eval_root}/comparison.md"
echo "Significance results: ${eval_root}/significance.md"
