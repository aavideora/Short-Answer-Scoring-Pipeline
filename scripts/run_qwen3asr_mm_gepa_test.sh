#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"

python_cmd=(conda run -n roars-judge python)
train_file="data/roars_v2/train_qwen3tts_qwen3asr_mm.jsonl"
eval_file="data/roars_v2/eval_qwen3tts_qwen3asr_mm.jsonl"
run_root="outputs/dspy_gepa/qwen3asr_mm_gepa_test"
eval_root="outputs/prompt_evaluation/qwen3asr_mm_gepa_test"
workers="${GEPA_WORKERS:-12}"

run_gepa() {
  local name="$1"
  local minibatch="$2"
  local template="${3:-}"
  local output_dir="${run_root}/${name}"

  if [[ -f "${output_dir}/summary.json" && -f "${output_dir}/optimized_program.json" ]]; then
    echo "Skipping completed run: ${name}"
    return
  fi
  if [[ -d "${output_dir}" && -n "$(find "${output_dir}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Incomplete output exists; inspect or move it before resuming: ${output_dir}" >&2
    exit 1
  fi

  local args=(
    scripts/optimize_roars_prompt_dspy_gepa.py
    --input "${train_file}"
    --output-dir "${output_dir}"
    --task-model gpt-5.6-luna
    --task-reasoning none
    --reflection-model gpt-5.6-sol
    --reflection-reasoning medium
    --reflection-minibatch-size "${minibatch}"
    --max-metric-calls 2000
    --max-workers "${workers}"
    --seed 0
    --seed-prompt author_zero_shot
    --confirm-external-data
  )
  if [[ -n "${template}" ]]; then
    args+=(--reflection-prompt-template-file "${template}")
  fi
  "${python_cmd[@]}" "${args[@]}"
}

evaluate_stage() {
  local stage="$1"
  shift
  local output_dir="${eval_root}/${stage}"
  if [[ -f "${output_dir}/summary.json" ]]; then
    echo "Skipping completed evaluation: ${stage}"
    return
  fi
  if [[ -d "${output_dir}" && -n "$(find "${output_dir}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Incomplete evaluation exists; inspect or move it before resuming: ${output_dir}" >&2
    exit 1
  fi
  "${python_cmd[@]}" scripts/evaluate_dspy_gepa_suite.py \
    --model gpt-5.6-luna \
    --reasoning none \
    --temperature 0 \
    --max-workers "${workers}" \
    --output-dir "${output_dir}" \
    --dataset "qwen3asr_mm=${eval_file}" \
    --include-author-zero-shot \
    "$@" \
    --confirm-external-data
}

for minibatch in 3 5 10 20; do
  run_gepa "default_mb${minibatch}" "${minibatch}"
done

evaluate_stage minibatch \
  --program "default_mb3=${run_root}/default_mb3/optimized_program.json" \
  --program "default_mb5=${run_root}/default_mb5/optimized_program.json" \
  --program "default_mb10=${run_root}/default_mb10/optimized_program.json" \
  --program "default_mb20=${run_root}/default_mb20/optimized_program.json"

best_minibatch="$({
  for minibatch in 3 5 10 20; do
    jq -r --arg minibatch "${minibatch}" \
      '[.gepa_validation_score, .optimized_validation.qwk, $minibatch] | @tsv' \
      "${run_root}/default_mb${minibatch}/summary.json"
  done
} | sort -k1,1nr -k2,2nr -k3,3n | head -1 | cut -f3)"
echo "Winning minibatch: ${best_minibatch}"

run_gepa "detailed_mb${best_minibatch}" "${best_minibatch}" \
  prompts/gepa_reflection_detailed_generalization.txt
run_gepa "light_asr_mb${best_minibatch}" "${best_minibatch}" \
  prompts/gepa_reflection_light_asr.txt
run_gepa "detailed_asr_mb${best_minibatch}" "${best_minibatch}" \
  prompts/gepa_reflection_detailed_asr.txt

evaluate_stage reflection_prompt \
  --program "default=${run_root}/default_mb${best_minibatch}/optimized_program.json" \
  --program "detailed=${run_root}/detailed_mb${best_minibatch}/optimized_program.json" \
  --program "light_asr=${run_root}/light_asr_mb${best_minibatch}/optimized_program.json" \
  --program "detailed_asr=${run_root}/detailed_asr_mb${best_minibatch}/optimized_program.json"

echo "Stages 1-3 complete. Results are under ${run_root} and ${eval_root}."
