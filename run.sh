#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python}"
export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

RUN_NAME="${RUN_NAME:-qwen36_27b_fewshot_passage_v1}"
export LLM_RUN_NAME="${LLM_RUN_NAME:-${RUN_NAME}}"

usage() {
  cat <<'USAGE'
Usage:
  ./run.sh smoke [scoring args...]      Dry-run scoring config, then regenerate metrics/exports
  ./run.sh score [scoring args...]      Call the configured LLM and update predictions
  ./run.sh evaluate                     Regenerate metric CSVs under outputs/eval
  ./run.sh export [--run-name NAME]     Regenerate workbook and Google Sheets payload
  ./run.sh all [scoring args...]        Run score, evaluate, and export

Examples:
  ./run.sh smoke --model gpt-4.1 --run-name gpt41_fewshot_passage_v1
  RUN_NAME=qwen36_27b_fewshot_passage_v1 ./run.sh export
USAGE
}

score() {
  "${PYTHON_BIN}" -m roars_pipeline.scoring "$@"
}

evaluate() {
  "${PYTHON_BIN}" -m roars_pipeline.evaluate
  "${PYTHON_BIN}" -m roars_pipeline.evaluate_detailed
  "${PYTHON_BIN}" -m roars_pipeline.evaluate_by_modality
}

export_results() {
  "${PYTHON_BIN}" -m roars_pipeline.export_workbook
  "${PYTHON_BIN}" -m roars_pipeline.export_google_sheets --run-name "${RUN_NAME}" "$@"
}

run_name_from_args() {
  local previous=""
  for arg in "$@"; do
    if [[ "${previous}" == "--run-name" ]]; then
      echo "${arg}"
      return
    fi
    if [[ "${arg}" == --run-name=* ]]; then
      echo "${arg#--run-name=}"
      return
    fi
    previous="${arg}"
  done
  echo "${RUN_NAME}"
}

command="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "${command}" in
  score)
    score "$@"
    ;;
  evaluate)
    evaluate
    ;;
  export)
    export_results "$@"
    ;;
  all)
    RUN_NAME="$(run_name_from_args "$@")"
    score "$@"
    evaluate
    export_results
    ;;
  smoke)
    RUN_NAME="$(run_name_from_args "$@")"
    score --dry-run "$@"
    evaluate
    export_results
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown command: ${command}" >&2
    usage >&2
    exit 2
    ;;
esac
