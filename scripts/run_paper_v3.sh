#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"

data_root="${V3_DATA_ROOT:-data/paper_v3}"
config_file="${V3_CONFIG:-experiments/paper_dspy_gepa_v3/conditions.tsv}"
preflight_only="${V3_PREFLIGHT_ONLY:-0}"
workers="${V3_WORKERS:-12}"
max_runtime_seconds="${V3_MAX_RUNTIME_SECONDS:-14400}"
validation_groups="${V3_VALIDATION_GROUPS:-2}"
run_root="outputs/dspy_gepa/paper_v3"
eval_root="outputs/prompt_evaluation/paper_v3"
log_root="outputs/run_logs/paper_v3"
python_cmd=(conda run -n roars-judge python)

usage() {
  echo "Usage: bash scripts/run_paper_v3.sh [--data-root DIR] [--config FILE] [--preflight-only]"
}

while (($#)); do
  case "$1" in
    --data-root)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      data_root="$2"
      shift 2
      ;;
    --config)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      config_file="$2"
      shift 2
      ;;
    --preflight-only)
      preflight_only=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

run_id="$(date -u +%Y%m%dT%H%M%SZ)"
log_file="${log_root}/${run_id}.log"
status_file="${log_root}/${run_id}.status.json"
plan_file="${log_root}/${run_id}.plan.tsv"
input_manifest="${log_root}/${run_id}.input_manifest.json"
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
  [[ -z "${ended_at_utc}" ]] || ended_at_json="\"${ended_at_utc}\""
  cat > "${temp_file}" <<EOF
{
  "run_id": "${run_id}",
  "state": "${state}",
  "current_stage": "${current_stage}",
  "started_at_utc": "${started_at_utc}",
  "ended_at_utc": ${ended_at_json},
  "exit_code": ${exit_code},
  "max_runtime_seconds": ${max_runtime_seconds},
  "config_file": "${config_file}",
  "data_root": "${data_root}",
  "log_file": "${log_file}",
  "input_manifest": "${input_manifest}"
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
    echo "ERROR: V3 exceeded ${max_runtime_seconds} seconds before ${current_stage}." >&2
    return 124
  fi
  if python3 scripts/run_command_with_timeout.py \
    --timeout-seconds "${remaining_seconds}" -- "$@"; then
    return 0
  else
    exit_code=$?
    [[ "${exit_code}" != "124" ]] || timed_out=1
    return "${exit_code}"
  fi
}

trap finish_run EXIT
write_status "running" 0

echo "V3 run ID: ${run_id}"
echo "Configuration: ${config_file}"
echo "Data root: ${data_root}"
echo "Maximum runtime: ${max_runtime_seconds} seconds"

current_stage="preflight"
write_status "running" 0
python3 scripts/validate_paper_v3_config.py \
  --config "${config_file}" \
  --data-root "${data_root}" \
  --manifest-out "${input_manifest}" \
  --emit-plan > "${plan_file}"

train_conditions=()
train_paths=()
eval_conditions=()
eval_paths=()
while IFS=$'\t' read -r condition train_path eval_path train_gepa evaluate; do
  if [[ "${train_gepa}" == "1" ]]; then
    train_conditions+=("${condition}")
    train_paths+=("${train_path}")
  fi
  if [[ "${evaluate}" == "1" ]]; then
    eval_conditions+=("${condition}")
    eval_paths+=("${eval_path}")
  fi
done < "${plan_file}"

echo "GEPA training conditions (${#train_conditions[@]}): ${train_conditions[*]}"
echo "Evaluation conditions (${#eval_conditions[@]}): ${eval_conditions[*]}"
echo "Validated input manifest: ${input_manifest}"
if [[ "${preflight_only}" == "1" ]]; then
  echo "Preflight passed. No external model calls were made."
  exit 0
fi

mkdir -p "${run_root}"
canonical_manifest="${run_root}/input_manifest.json"
if [[ -f "${canonical_manifest}" ]]; then
  if ! cmp -s "${input_manifest}" "${canonical_manifest}"; then
    echo "V3 input configuration differs from the existing run manifest." >&2
    echo "Use a new versioned experiment/output root; do not mix runs." >&2
    exit 1
  fi
else
  cp "${input_manifest}" "${canonical_manifest}"
fi

run_gepa() {
  local condition="$1"
  local input_path="$2"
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
    --input "${input_path}" \
    --output-dir "${output_dir}" \
    --task-model gpt-5.6-luna \
    --task-reasoning none \
    --reflection-model gpt-5.6-sol \
    --reflection-reasoning medium \
    --validation-groups "${validation_groups}" \
    --reflection-minibatch-size 3 \
    --max-metric-calls 2000 \
    --max-workers "${workers}" \
    --seed 0 \
    --seed-prompt author_zero_shot \
    --confirm-external-data
}

for index in "${!train_conditions[@]}"; do
  run_gepa "${train_conditions[$index]}" "${train_paths[$index]}"
done

current_stage="external_evaluation"
write_status "running" 0
if [[ -f "${eval_root}/summary.json" ]]; then
  echo "Skipping completed external evaluation"
elif [[ -d "${eval_root}" && -n "$(find "${eval_root}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Incomplete evaluation output exists; inspect or move it: ${eval_root}" >&2
  exit 1
else
  evaluation_command=(
    "${python_cmd[@]}" scripts/evaluate_dspy_gepa_suite.py
    --model gpt-5.6-luna
    --reasoning none
    --temperature 0
    --max-workers "${workers}"
    --output-dir "${eval_root}"
    --include-author-zero-shot
  )
  for condition in "${train_conditions[@]}"; do
    evaluation_command+=(
      --program "gepa_${condition}=${run_root}/${condition}/optimized_program.json"
    )
  done
  for index in "${!eval_conditions[@]}"; do
    evaluation_command+=(
      --dataset "${eval_conditions[$index]}=${eval_paths[$index]}"
    )
  done
  evaluation_command+=(--confirm-external-data)
  run_with_deadline "${evaluation_command[@]}"
  cp "${input_manifest}" "${eval_root}/input_manifest.json"
fi

current_stage="significance"
write_status "running" 0
if [[ -f "${eval_root}/significance.json" ]]; then
  echo "Skipping completed significance analysis"
else
  run_with_deadline "${python_cmd[@]}" scripts/analyze_dynamic_gepa_significance.py \
    --evaluation-dir "${eval_root}" \
    --output-dir "${eval_root}" \
    --iterations 10000 \
    --seed 0
fi

current_stage="complete"
write_status "running" 0
echo "Paper V3 experiment complete."
echo "Optimized prompts: ${run_root}/<condition>/optimized_instruction.txt"
echo "External results: ${eval_root}/comparison.md"
echo "Significance results: ${eval_root}/significance.md"
