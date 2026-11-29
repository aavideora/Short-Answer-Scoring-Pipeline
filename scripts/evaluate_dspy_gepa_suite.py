#!/usr/bin/env python3
"""Evaluate compiled DSPy-GEPA judges on the standard ROARS evaluation sets."""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from optimize_roars_prompt_dspy_gepa import (
    PROJECT_ROOT,
    RoarsJudge,
    load_env,
    make_lms,
    ordinal_utility,
    parse_label,
    read_jsonl,
    sha256,
)
from roars_pipeline.evaluate_by_modality import cohen_kappa
from roars_pipeline.prompts import THREE_CLASS_ZERO_SHOT_SYSTEM_PROMPT

import dspy


DEFAULT_DATASETS = {
    "manual_original": PROJECT_ROOT / "data/roars/eval_original.jsonl",
    "gpt4o_context": PROJECT_ROOT / "data/roars/eval_gpt4o_context.jsonl",
    "gpt4o_no_prompt": PROJECT_ROOT / "data/roars/eval_gpt4o_no_prompt.jsonl",
    "qwen3tts_parakeet": PROJECT_ROOT / "data/roars/eval_qwen3tts_parakeet.jsonl",
    "qwen3tts_qwen3asr": PROJECT_ROOT / "data/roars/eval_qwen3tts_qwen3asr.jsonl",
}
DEFAULT_PROGRAMS = {
    "gepa_manual": (
        PROJECT_ROOT
        / "outputs/dspy_gepa/train_manual_author_zero_shot_seed/optimized_program.json"
    ),
    "gepa_gpt4o_context": (
        PROJECT_ROOT
        / "outputs/dspy_gepa/train_gpt4o_context_author_zero_shot_seed/optimized_program.json"
    ),
    "gepa_gpt4o_no_prompt": (
        PROJECT_ROOT
        / "outputs/dspy_gepa/train_gpt4o_no_prompt_author_zero_shot_seed/optimized_program.json"
    ),
    "gepa_qwen3tts_parakeet": (
        PROJECT_ROOT
        / "outputs/dspy_gepa/train_qwen3tts_parakeet_author_zero_shot_seed/optimized_program.json"
    ),
    "gepa_qwen3tts_qwen3asr": (
        PROJECT_ROOT
        / "outputs/dspy_gepa/train_qwen3tts_qwen3asr_author_zero_shot_seed/optimized_program.json"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--reasoning", default="none")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-workers", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--program",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Evaluate a named compiled DSPy program; repeatable. Replaces the default program list.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Evaluate a named JSONL dataset; repeatable. Replaces the default dataset list.",
    )
    parser.add_argument(
        "--include-basic",
        action="store_true",
        help="Also evaluate the unoptimized basic DSPy program.",
    )
    parser.add_argument(
        "--include-author-zero-shot",
        action="store_true",
        help="Also evaluate the author zero-shot instruction through the DSPy program.",
    )
    parser.add_argument("--confirm-external-data", action="store_true")
    return parser.parse_args()


def parse_named_paths(
    values: list[str], defaults: dict[str, Path], option_name: str
) -> dict[str, Path]:
    if not values:
        return dict(defaults)
    selected: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"Invalid {option_name} {value!r}; expected NAME=PATH")
        name, raw_path = value.split("=", 1)
        if not name or not raw_path:
            raise SystemExit(f"Invalid {option_name} {value!r}; expected NAME=PATH")
        selected[name] = Path(raw_path)
    return selected


def main() -> None:
    args = parse_args()
    if not args.confirm_external_data:
        raise SystemExit("Refusing to transmit student data without --confirm-external-data")
    load_env(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise SystemExit("OPENAI_API_KEY is not configured")
    program_paths = parse_named_paths(args.program, DEFAULT_PROGRAMS, "--program")
    dataset_paths = parse_named_paths(args.dataset, DEFAULT_DATASETS, "--dataset")
    missing = [path for path in [*dataset_paths.values(), *program_paths.values()] if not path.exists()]
    if missing:
        raise SystemExit("Missing required files:\n" + "\n".join(str(path) for path in missing))

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or (
        PROJECT_ROOT / "outputs/prompt_evaluation" / f"dspy_gepa_suite_luna_none_{timestamp}"
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    task_lm, _ = make_lms(
        args.model,
        args.reasoning,
        "gpt-5.6-sol",
        "medium",
        task_temperature=args.temperature,
    )
    dspy.configure(lm=task_lm, track_usage=True)
    programs: dict[str, RoarsJudge] = {}
    if args.include_basic:
        programs["dspy_basic_seed"] = RoarsJudge()
    if args.include_author_zero_shot:
        programs["dspy_author_zero_shot"] = RoarsJudge(THREE_CLASS_ZERO_SHOT_SYSTEM_PROMPT)
    for name, path in program_paths.items():
        program = RoarsJudge()
        program.load(path)
        programs[name] = program
        (output_dir / f"{name}_instruction.txt").write_text(
            program.judge.signature.instructions + "\n", encoding="utf-8"
        )

    datasets = {name: read_jsonl(path) for name, path in dataset_paths.items()}
    records_by_run: dict[tuple[str, str], list[dict[str, Any] | None]] = {
        (dataset_name, program_name): [None] * len(rows)
        for dataset_name, rows in datasets.items()
        for program_name in programs
    }
    futures: dict[Any, tuple[str, str, int]] = {}
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        for dataset_name, rows in datasets.items():
            for program_name, program in programs.items():
                for index, row in enumerate(rows):
                    future = executor.submit(program, reading_item=str(row["user"]))
                    futures[future] = (dataset_name, program_name, index)

        completed = 0
        for future in as_completed(futures):
            dataset_name, program_name, index = futures[future]
            row = datasets[dataset_name][index]
            try:
                output = future.result()
                raw = str(getattr(output, "label", ""))
                prediction = parse_label(raw)
                error = None if prediction is not None else "Unparseable label"
            except Exception as exc:
                raw = ""
                prediction = None
                error = f"{type(exc).__name__}: {exc}"
            records_by_run[(dataset_name, program_name)][index] = {
                "index": index,
                "student": row.get("student", ""),
                "group_key": row.get("group_key", ""),
                "target": int(row["target"]),
                "prediction": prediction,
                "raw_output": raw,
                "error": error,
            }
            completed += 1
            if completed % 100 == 0 or completed == len(futures):
                print(f"Completed {completed}/{len(futures)}", flush=True)

    results: list[dict[str, Any]] = []
    for (dataset_name, program_name), possible_records in records_by_run.items():
        records = [record for record in possible_records if record is not None]
        valid = [record for record in records if record["prediction"] in {0, 1, 2}]
        pairs = [(record["target"], record["prediction"]) for record in valid]
        dataset_dir = output_dir / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = dataset_dir / f"{program_name}_predictions.jsonl"
        with predictions_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        results.append(
            {
                "dataset": dataset_name,
                "program": program_name,
                "qwk": float(cohen_kappa(pairs, [0, 1, 2], "quadratic")) if pairs else None,
                "accuracy": (
                    sum(gold == prediction for gold, prediction in pairs) / len(pairs)
                    if pairs
                    else None
                ),
                "mean_ordinal_utility": (
                    sum(ordinal_utility(record["target"], record["prediction"]) for record in records)
                    / len(records)
                    if records
                    else None
                ),
                "n_input_rows": len(records),
                "n_scored_rows": len(valid),
                "n_invalid_rows": len(records) - len(valid),
                "predictions": str(predictions_path.resolve()),
            }
        )
    results.sort(key=lambda item: (item["dataset"], item["program"]))

    summary = {
        "created_at_utc": timestamp,
        "implementation": "compiled dspy.GEPA programs",
        "model": args.model,
        "reasoning_effort": args.reasoning,
        "temperature": args.temperature,
        "datasets": {
            name: {"path": str(path.resolve()), "sha256": sha256(path), "rows": len(datasets[name])}
            for name, path in dataset_paths.items()
        },
        "programs": {
            **(
                {"dspy_basic_seed": {"path": None, "source": "built-in basic instruction"}}
                if args.include_basic
                else {}
            ),
            **(
                {
                    "dspy_author_zero_shot": {
                        "path": None,
                        "source": "THREE_CLASS_ZERO_SHOT_SYSTEM_PROMPT",
                    }
                }
                if args.include_author_zero_shot
                else {}
            ),
            **{
                name: {"path": str(path.resolve()), "sha256": sha256(path)}
                for name, path in program_paths.items()
            },
        },
        "results": results,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    fields = [
        "dataset",
        "program",
        "qwk",
        "accuracy",
        "mean_ordinal_utility",
        "n_input_rows",
        "n_scored_rows",
        "n_invalid_rows",
    ]
    with (output_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in results)

    by_dataset = {dataset: {} for dataset in dataset_paths}
    for row in results:
        by_dataset[row["dataset"]][row["program"]] = row["qwk"]
    program_names = list(programs)
    lines = [
        "| Evaluation set | " + " | ".join(program_names) + " |",
        "|---|" + "---:|" * len(program_names),
    ]
    for dataset_name in dataset_paths:
        values = by_dataset[dataset_name]
        lines.append(
            f"| {dataset_name} | "
            + " | ".join(f"{values[name]:.4f}" for name in program_names)
            + " |"
        )
    (output_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
