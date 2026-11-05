#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
trial_py="${ROARS_GEPA_PYTHON:-python}"
trial=experiments/gepa_cross_modality_qwk/run.py
out="${ROARS_GEPA_OUTPUT_DIR:-outputs/gepa_cross_modality_qwk}"
mkdir -p "$out"
"$trial_py" -u "$trial" probe > "$out/probe.log" 2>&1
pids=()
for source in manual gpt4o_context qwen3asr; do
    "$trial_py" -u "$trial" train "$source" > "$out/$source.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ $status == 0 ]]
"$trial_py" -u "$trial" lock
"$trial_py" -u "$trial" eval
