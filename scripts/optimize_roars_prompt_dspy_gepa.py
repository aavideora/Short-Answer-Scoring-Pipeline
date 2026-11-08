#!/usr/bin/env python3
"""Optimize the ROARS three-class judge with DSPy's dspy.GEPA optimizer."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

# Keep DSPy's cache inside the project instead of writing to the user's home directory.
os.environ.setdefault("DSPY_CACHEDIR", str(PROJECT_ROOT / "tmp" / "dspy_cache"))

import dspy  # noqa: E402
from gepa.strategies.instruction_proposal import InstructionProposalSignature  # noqa: E402

from roars_pipeline.evaluate_by_modality import cohen_kappa  # noqa: E402
from roars_pipeline.prompts import THREE_CLASS_ZERO_SHOT_SYSTEM_PROMPT  # noqa: E402


LABELS = {0, 1, 2}
DEFAULT_SEED_INSTRUCTION = """Score a child's response to a reading-comprehension question.

Use exactly one label:
0 = incorrect, irrelevant, contradictory, blank, or showing no meaningful understanding
1 = partially correct or relevant, but incomplete, vague, or containing an important error
2 = correct and containing the essential answer

Judge meaning rather than grammar, spelling, response length, or exact wording. Children may answer with short fragments. Use only the supplied story to determine correctness. Return only the label 0, 1, or 2."""


class RoarsScoringSignature(dspy.Signature):
    """This instruction is replaced with DEFAULT_SEED_INSTRUCTION before optimization."""

    reading_item: str = dspy.InputField(
        desc="The story, reading-comprehension question, and child's response to score."
    )
    label: str = dspy.OutputField(desc="Exactly one label: 0, 1, or 2.")


class RoarsJudge(dspy.Module):
    def __init__(self, instruction: str = DEFAULT_SEED_INSTRUCTION) -> None:
        super().__init__()
        signature = RoarsScoringSignature.with_instructions(instruction)
        self.judge = dspy.Predict(signature)

    def forward(self, reading_item: str) -> dspy.Prediction:
        return self.judge(reading_item=reading_item)


class TemplateInstructionProposer:
    """Use a replacement reflection template through DSPy's proposer hook."""

    def __init__(self, template: str) -> None:
        InstructionProposalSignature.validate_prompt_template(template)
        self.template = template

    def __call__(
        self,
        candidate: dict[str, str],
        reflective_dataset: dict[str, list[dict[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        # DSPy runs custom proposers in the reflection LM's context.
        def reflect(prompt: str) -> str:
            output = dspy.settings.lm(prompt)[0]
            return output["text"] if isinstance(output, dict) else output

        return {
            name: InstructionProposalSignature.run(
                lm=reflect,
                input_dict={
                    "current_instruction_doc": candidate[name],
                    "dataset_with_feedback": reflective_dataset[name],
                    "prompt_template": self.template,
                },
            )["new_instruction"]
            for name in components_to_update
        }


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_group_key(value: Any) -> str:
    return re.sub(r"\|\|(\d+)\.0\|\|", r"||\1||", str(value))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = {"group_key", "user", "target"} - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_number} is missing {sorted(missing)}")
            target = int(row["target"])
            if target not in LABELS:
                raise ValueError(f"{path}:{line_number} has invalid target {target!r}")
            row["target"] = target
            row["_row_id"] = f"row-{line_number:04d}"
            row["_source_line"] = line_number
            rows.append(row)
    if not rows:
        raise ValueError(f"No examples found in {path}")
    return rows


def choose_group_split(
    rows: list[dict[str, Any]], validation_groups: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Match the deterministic whole-question split used by the standalone run."""
    groups = sorted({canonical_group_key(row["group_key"]) for row in rows})
    if validation_groups < 1 or validation_groups >= len(groups):
        raise ValueError(
            f"--validation-groups must be between 1 and {len(groups) - 1}; got {validation_groups}"
        )
    overall = Counter(row["target"] for row in rows)
    overall_props = {label: overall[label] / len(rows) for label in LABELS}
    target_size = len(rows) * validation_groups / len(groups)
    best: tuple[float, tuple[str, ...]] | None = None
    for selected in itertools.combinations(groups, validation_groups):
        selected_set = set(selected)
        val_rows = [
            row for row in rows if canonical_group_key(row["group_key"]) in selected_set
        ]
        counts = Counter(row["target"] for row in val_rows)
        if any(counts[label] == 0 for label in LABELS):
            continue
        distribution_error = sum(
            abs(counts[label] / len(val_rows) - overall_props[label]) for label in LABELS
        )
        size_error = abs(len(val_rows) - target_size) / len(rows)
        candidate = (distribution_error + size_error, selected)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("Could not create a validation split containing all three labels")
    val_group_set = set(best[1])
    train = [row for row in rows if canonical_group_key(row["group_key"]) not in val_group_set]
    val = [row for row in rows if canonical_group_key(row["group_key"]) in val_group_set]
    return train, val, list(best[1])


def to_examples(rows: list[dict[str, Any]]) -> list[dspy.Example]:
    return [
        dspy.Example(
            reading_item=str(row["user"]),
            target=int(row["target"]),
            row_id=row["_row_id"],
            group_key=canonical_group_key(row["group_key"]),
        ).with_inputs("reading_item")
        for row in rows
    ]


def parse_label(value: Any) -> int | None:
    cleaned = str(value or "").strip()
    cleaned = re.sub(
        r"\n?\[\[\s*##\s*completed\s*##\s*\]\s*\]\s*$", "", cleaned
    ).strip()
    if cleaned in {"0", "1", "2"}:
        return int(cleaned)
    match = re.fullmatch(
        r"(?:final(?:\s+answer)?|answer|label|score|output|ouput)\s*[:=]\s*([0-2])[.!]?",
        cleaned,
        flags=re.IGNORECASE,
    )
    if match:
        return int(match.group(1))
    lines = [line.strip().rstrip(".") for line in cleaned.splitlines() if line.strip()]
    if lines and lines[-1] in {"0", "1", "2"}:
        return int(lines[-1])
    return None


def ordinal_utility(gold: int, prediction: int | None) -> float:
    return 0.0 if prediction is None else 1.0 - ((gold - prediction) / 2.0) ** 2


def gepa_metric(
    example: dspy.Example,
    prediction: dspy.Prediction,
    trace: Any = None,
    pred_name: str | None = None,
    pred_trace: Any = None,
) -> dspy.Prediction:
    del trace, pred_name, pred_trace
    gold = int(example.target)
    predicted = parse_label(getattr(prediction, "label", None))
    score = ordinal_utility(gold, predicted)
    if predicted is None:
        feedback = (
            f"The output was not a parseable 0, 1, or 2; the human label is {gold}. "
            "Make the output-format rule unambiguous."
        )
    elif predicted == gold:
        feedback = f"Correct: the predicted and human labels are both {gold}. Preserve this behavior."
    else:
        feedback = (
            f"Incorrect: the predicted label is {predicted}, but the human label is {gold} "
            f"(ordinal distance {abs(predicted - gold)}). Infer a general scoring rule from "
            "this error; do not memorize student names or exact answers."
        )
    return dspy.Prediction(score=score, feedback=feedback)


def make_lms(
    task_model: str,
    task_reasoning: str,
    reflection_model: str,
    reflection_reasoning: str,
    task_temperature: float | None = None,
):
    task_lm = dspy.LM(
        f"openai/{task_model}",
        model_type="responses",
        temperature=task_temperature,
        max_tokens=16000,
        reasoning_effort=task_reasoning,
        cache=False,
        store=False,
        num_retries=5,
    )
    reflection_lm = dspy.LM(
        f"openai/{reflection_model}",
        model_type="responses",
        temperature=None,
        max_tokens=16000,
        reasoning_effort=reflection_reasoning,
        cache=False,
        store=False,
        num_retries=5,
    )
    return task_lm, reflection_lm


def summarize_history(lm: dspy.LM) -> dict[str, Any]:
    input_tokens = 0
    output_tokens = 0
    reported_cost = 0.0
    for entry in lm.history:
        usage = entry.get("usage") or {}
        input_tokens += int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
        output_tokens += int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
        if entry.get("cost") is not None:
            reported_cost += float(entry["cost"])
    return {
        "calls_retained_in_history": len(lm.history),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "provider_reported_cost_usd": reported_cost,
    }


def evaluate_program(
    program: RoarsJudge, rows: list[dict[str, Any]], max_workers: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any] | None] = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(program, reading_item=str(row["user"])): index
            for index, row in enumerate(rows)
        }
        for future in as_completed(futures):
            index = futures[future]
            row = rows[index]
            try:
                output = future.result()
                raw = str(getattr(output, "label", ""))
                predicted = parse_label(raw)
                error = None if predicted is not None else "Unparseable label"
            except Exception as exc:
                raw = ""
                predicted = None
                error = f"{type(exc).__name__}: {exc}"
            records[index] = {
                "row_id": row["_row_id"],
                "source_line": row["_source_line"],
                "group_key": canonical_group_key(row["group_key"]),
                "student": row.get("student", ""),
                "target": int(row["target"]),
                "prediction": predicted,
                "raw_output": raw,
                "score": ordinal_utility(int(row["target"]), predicted),
                "error": error,
            }
    completed = [record for record in records if record is not None]
    valid = [record for record in completed if record["prediction"] in LABELS]
    pairs = [(record["target"], record["prediction"]) for record in valid]
    metrics = {
        "n_rows": len(rows),
        "n_valid": len(valid),
        "n_invalid": len(rows) - len(valid),
        "mean_ordinal_utility": (
            sum(record["score"] for record in completed) / len(completed) if completed else None
        ),
        "accuracy": (
            sum(gold == predicted for gold, predicted in pairs) / len(pairs) if pairs else None
        ),
        "qwk": float(cohen_kappa(pairs, [0, 1, 2], "quadratic")) if pairs else None,
    }
    return metrics, completed


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-model", default="gpt-5.6-luna")
    parser.add_argument("--task-reasoning", default="none")
    parser.add_argument("--reflection-model", default="gpt-5.6-sol")
    parser.add_argument("--reflection-reasoning", default="medium")
    parser.add_argument(
        "--reflection-prompt-template-file",
        type=Path,
        help="UTF-8 replacement for the entire GEPA reflection template; must contain "
        "<curr_param> and <side_info>. Read once at startup.",
    )
    parser.add_argument("--validation-groups", type=int, default=2)
    parser.add_argument("--reflection-minibatch-size", type=int, default=3)
    parser.add_argument("--max-metric-calls", type=int, default=2000)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--seed-prompt",
        choices=("generic", "author_zero_shot"),
        default="generic",
        help="Instruction used to initialize the DSPy judge before GEPA optimization.",
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--confirm-external-data", action="store_true")
    args = parser.parse_args(argv)
    args.reflection_prompt_template = None
    if args.reflection_prompt_template_file is not None:
        try:
            args.reflection_prompt_template = args.reflection_prompt_template_file.read_text(
                encoding="utf-8"
            )
            InstructionProposalSignature.validate_prompt_template(args.reflection_prompt_template)
        except (OSError, UnicodeError, ValueError) as exc:
            parser.error(f"Invalid --reflection-prompt-template-file: {exc}")
    return args


def main() -> None:
    args = parse_args()
    reflection_template = (
        args.reflection_prompt_template
        if args.reflection_prompt_template is not None
        else InstructionProposalSignature.default_prompt_template
    )
    if not args.confirm_external_data:
        raise SystemExit("Refusing to transmit student data without --confirm-external-data")
    load_env(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise SystemExit("OPENAI_API_KEY is not configured")
    if not args.input.exists():
        raise SystemExit(f"Input not found: {args.input}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "tmp" / "dspy_cache").mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(args.input)
    train_rows, val_rows, val_groups = choose_group_split(rows, args.validation_groups)
    task_lm, reflection_lm = make_lms(
        args.task_model,
        args.task_reasoning,
        args.reflection_model,
        args.reflection_reasoning,
    )
    dspy.configure(lm=task_lm, track_usage=True)
    seed_instruction = (
        THREE_CLASS_ZERO_SHOT_SYSTEM_PROMPT
        if args.seed_prompt == "author_zero_shot"
        else DEFAULT_SEED_INSTRUCTION
    )
    student = RoarsJudge(seed_instruction)

    if args.smoke_test:
        prediction = student(reading_item=str(rows[0]["user"]))
        reflection_reply = reflection_lm("Reply with exactly OK.")
        result = {
            "task_raw_label": str(getattr(prediction, "label", "")),
            "task_parsed_label": parse_label(getattr(prediction, "label", None)),
            "reflection_reply": reflection_reply,
        }
        (args.output_dir / "smoke_test.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest = {
        "created_at_utc": timestamp,
        "implementation": "dspy.GEPA",
        "dspy_version": getattr(dspy, "__version__", "unknown"),
        "input": str(args.input.resolve()),
        "input_sha256": sha256(args.input),
        "seed_instruction": args.seed_prompt,
        "split": {
            "method": "whole-question-group holdout",
            "validation_groups": val_groups,
            "train_rows": len(train_rows),
            "validation_rows": len(val_rows),
            "train_label_counts": dict(sorted(Counter(row["target"] for row in train_rows).items())),
            "validation_label_counts": dict(
                sorted(Counter(row["target"] for row in val_rows).items())
            ),
        },
        "task_model": args.task_model,
        "task_reasoning": args.task_reasoning,
        "reflection_model": args.reflection_model,
        "reflection_reasoning": args.reflection_reasoning,
        "reflection_prompt_template": {
            "source": (
                str(args.reflection_prompt_template_file.resolve())
                if args.reflection_prompt_template_file is not None
                else "GEPA default"
            ),
            "artifact": "reflection_prompt_template.txt",
            "sha256": hashlib.sha256(reflection_template.encode("utf-8")).hexdigest(),
        },
        "max_metric_calls": args.max_metric_calls,
        "reflection_minibatch_size": args.reflection_minibatch_size,
        "seed": args.seed,
        "external_student_data_confirmed": True,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "seed_instruction.txt").write_text(
        seed_instruction.rstrip() + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)

    (args.output_dir / "reflection_prompt_template.txt").write_text(
        reflection_template, encoding="utf-8"
    )

    optimizer = dspy.GEPA(
        metric=gepa_metric,
        max_metric_calls=args.max_metric_calls,
        reflection_minibatch_size=args.reflection_minibatch_size,
        reflection_lm=reflection_lm,
        instruction_proposer=(
            TemplateInstructionProposer(args.reflection_prompt_template)
            if args.reflection_prompt_template is not None
            else None
        ),
        num_threads=args.max_workers,
        use_merge=False,
        log_dir=str(args.output_dir / "gepa_run"),
        track_stats=True,
        seed=args.seed,
    )
    optimized = optimizer.compile(
        student,
        trainset=to_examples(train_rows),
        valset=to_examples(val_rows),
    )

    optimized_instruction = optimized.judge.signature.instructions
    (args.output_dir / "optimized_instruction.txt").write_text(
        optimized_instruction + "\n", encoding="utf-8"
    )
    optimized.save(args.output_dir / "optimized_program.json")

    seed_metrics, seed_records = evaluate_program(student, val_rows, args.max_workers)
    best_metrics, best_records = evaluate_program(optimized, val_rows, args.max_workers)
    write_jsonl(args.output_dir / "seed_validation_predictions.jsonl", seed_records)
    write_jsonl(args.output_dir / "optimized_validation_predictions.jsonl", best_records)

    details = optimized.detailed_results
    summary = {
        "best_candidate_index": details.best_idx,
        "num_candidates": len(details.candidates),
        "gepa_validation_score": details.val_aggregate_scores[details.best_idx],
        "gepa_total_metric_calls": details.total_metric_calls,
        "gepa_full_validation_evaluations": details.num_full_val_evals,
        "seed_validation": seed_metrics,
        "optimized_validation": best_metrics,
        "task_lm_usage": summarize_history(task_lm),
        "reflection_lm_usage": summarize_history(reflection_lm),
        "output_dir": str(args.output_dir.resolve()),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
