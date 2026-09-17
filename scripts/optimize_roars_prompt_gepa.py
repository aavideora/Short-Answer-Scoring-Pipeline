#!/usr/bin/env python3
"""Optimize a ROARS three-class judge prompt with GEPA.

The input JSONL is split by question group. GEPA sees labels from the training
groups while choosing candidates by performance on held-out validation groups.
The script calls Luna for scoring and Sol for GEPA's prompt reflection.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import gepa
from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from roars_pipeline.evaluate_by_modality import cohen_kappa  # noqa: E402


LABELS = {0, 1, 2}
DEFAULT_SEED_PROMPT = """You are an LLM judge scoring a child's answer to a reading-comprehension question.

You will receive a story, a question, and a child's response. Score the response using exactly one label:

0 = incorrect, irrelevant, contradictory, blank, or showing no meaningful understanding
1 = partially correct or relevant, but incomplete, vague, or containing an important error
2 = correct and containing the essential answer

Judge meaning rather than grammar, spelling, response length, or exact wording. Children may answer with short fragments. Use only the supplied story to determine correctness.

Output exactly one character—0, 1, or 2—and nothing else."""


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


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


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


def canonical_group_key(value: Any) -> str:
    return re.sub(r"\|\|(\d+)\.0\|\|", r"||\1||", str(value))


def choose_group_split(
    rows: list[dict[str, Any]], validation_groups: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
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
        score = distribution_error + size_error
        candidate = (score, selected)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("Could not create a validation split containing all three labels")

    val_group_set = set(best[1])
    train = [row for row in rows if canonical_group_key(row["group_key"]) not in val_group_set]
    val = [row for row in rows if canonical_group_key(row["group_key"]) in val_group_set]
    return train, val, list(best[1])


def parse_label(text: str) -> int | None:
    cleaned = text.strip()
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


class OpenAIReflectionLM:
    """Minimal GEPA reflection LM with conservative cost tracking."""

    def __init__(
        self,
        client: OpenAI,
        model: str,
        reasoning_effort: str,
        max_output_tokens: int,
        input_price_per_million: float,
        output_price_per_million: float,
    ) -> None:
        self.client = client
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.input_price_per_million = input_price_per_million
        self.output_price_per_million = output_price_per_million
        self.total_cost = 0.0
        self.total_tokens_in = 0
        self.total_tokens_out = 0
        self.calls = 0

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        response = self.client.responses.create(
            model=self.model,
            reasoning={"effort": self.reasoning_effort},
            input=prompt,
            max_output_tokens=self.max_output_tokens,
            store=False,
        )
        tokens_in = int(response.usage.input_tokens if response.usage else 0)
        tokens_out = int(response.usage.output_tokens if response.usage else 0)
        self.total_tokens_in += tokens_in
        self.total_tokens_out += tokens_out
        self.total_cost += (
            tokens_in * self.input_price_per_million
            + tokens_out * self.output_price_per_million
        ) / 1_000_000
        self.calls += 1
        return response.output_text


class RoarsJudgeAdapter(GEPAAdapter[dict[str, Any], dict[str, Any], dict[str, Any]]):
    def __init__(
        self,
        client: OpenAI,
        model: str,
        reasoning_effort: str,
        max_workers: int,
        input_price_per_million: float,
        output_price_per_million: float,
    ) -> None:
        self.client = client
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_workers = max_workers
        self.input_price_per_million = input_price_per_million
        self.output_price_per_million = output_price_per_million
        self._lock = threading.Lock()
        self.total_tokens_in = 0
        self.total_tokens_out = 0
        self.total_cost = 0.0
        self.calls = 0

    def _score_one(self, row: dict[str, Any], system_prompt: str) -> dict[str, Any]:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                temperature=0,
                max_completion_tokens=32,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": str(row["user"])},
                ],
            )
            raw_output = (response.choices[0].message.content or "").strip()
            prediction = parse_label(raw_output)
            usage = response.usage
            tokens_in = int(usage.prompt_tokens if usage else 0)
            tokens_out = int(usage.completion_tokens if usage else 0)
            with self._lock:
                self.total_tokens_in += tokens_in
                self.total_tokens_out += tokens_out
                self.total_cost += (
                    tokens_in * self.input_price_per_million
                    + tokens_out * self.output_price_per_million
                ) / 1_000_000
                self.calls += 1
            error = None if prediction is not None else "Model did not return a parseable label"
        except Exception as exc:  # individual examples must not abort a GEPA batch
            raw_output = ""
            prediction = None
            error = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self.calls += 1

        gold = int(row["target"])
        score = 0.0 if prediction is None else 1.0 - ((gold - prediction) / 2.0) ** 2
        return {
            "row_id": row["_row_id"],
            "group_key": canonical_group_key(row["group_key"]),
            "input_text": str(row["user"]),
            "gold": gold,
            "prediction": prediction,
            "raw_output": raw_output,
            "score": score,
            "error": error,
        }

    def evaluate(
        self,
        batch: list[dict[str, Any]],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[dict[str, Any], dict[str, Any]]:
        system_prompt = candidate["system_prompt"]
        results: list[dict[str, Any] | None] = [None] * len(batch)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._score_one, row, system_prompt): index
                for index, row in enumerate(batch)
            }
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        completed = [result for result in results if result is not None]
        outputs = [
            {
                "prediction": result["prediction"],
                "raw_output": result["raw_output"],
                "error": result["error"],
            }
            for result in completed
        ]
        trajectories = completed if capture_traces else None
        return EvaluationBatch(
            outputs=outputs,
            scores=[float(result["score"]) for result in completed],
            trajectories=trajectories,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[dict[str, Any], dict[str, Any]],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        if eval_batch.trajectories is None:
            raise ValueError("GEPA requested reflection without captured trajectories")
        records: list[dict[str, Any]] = []
        for trajectory in eval_batch.trajectories:
            prediction = trajectory["prediction"]
            gold = trajectory["gold"]
            if prediction is None:
                feedback = (
                    f"The judge output could not be parsed; the human label is {gold}. "
                    "Make the output-format instruction unambiguous."
                )
            elif prediction == gold:
                feedback = f"Correct: both the judge and human label are {gold}. Preserve this behavior."
            else:
                distance = abs(prediction - gold)
                feedback = (
                    f"Incorrect: the judge predicted {prediction}, but the human label is {gold} "
                    f"(ordinal distance {distance}). Infer a general scoring rule from this error; "
                    "do not memorize student names or exact answers."
                )
            records.append(
                {
                    "Inputs": {
                        "group_key": trajectory["group_key"],
                        "child_reading_comprehension_item": trajectory["input_text"],
                    },
                    "Generated Outputs": {
                        "raw_output": trajectory["raw_output"],
                        "parsed_label": prediction,
                    },
                    "Feedback": feedback,
                }
            )
        return {component: records for component in components_to_update}


def summarize_evaluation(
    rows: list[dict[str, Any]], evaluation: EvaluationBatch[dict[str, Any], dict[str, Any]]
) -> dict[str, Any]:
    outputs = evaluation.outputs
    valid_pairs = [
        (int(row["target"]), int(output["prediction"]))
        for row, output in zip(rows, outputs)
        if output["prediction"] in LABELS
    ]
    qwk = (
        float(cohen_kappa(valid_pairs, [0, 1, 2], "quadratic"))
        if valid_pairs
        else None
    )
    exact = sum(gold == prediction for gold, prediction in valid_pairs)
    return {
        "n_rows": len(rows),
        "n_valid": len(valid_pairs),
        "n_invalid": len(rows) - len(valid_pairs),
        "mean_ordinal_utility": sum(evaluation.scores) / len(evaluation.scores),
        "accuracy": exact / len(valid_pairs) if valid_pairs else None,
        "qwk": qwk,
    }


def write_predictions(
    path: Path,
    rows: list[dict[str, Any]],
    evaluation: EvaluationBatch[dict[str, Any], dict[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row, output, score in zip(rows, evaluation.outputs, evaluation.scores):
            record = {
                "row_id": row["_row_id"],
                "source_line": row["_source_line"],
                "group_key": canonical_group_key(row["group_key"]),
                "student": row.get("student", ""),
                "target": row["target"],
                "prediction": output["prediction"],
                "raw_output": output["raw_output"],
                "score": score,
                "error": output["error"],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--seed-prompt",
        type=Path,
        default=None,
        help="Optional prompt file; defaults to the script's generic data-independent prompt",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--task-model", default="gpt-5.6-luna")
    parser.add_argument("--task-reasoning", default="none")
    parser.add_argument("--reflection-model", default="gpt-5.6-sol")
    parser.add_argument("--reflection-reasoning", default="medium")
    parser.add_argument("--validation-groups", type=int, default=2)
    parser.add_argument("--reflection-minibatch-size", type=int, default=3)
    parser.add_argument("--max-metric-calls", type=int, default=2000)
    parser.add_argument("--max-reflection-cost", type=float, default=4.0)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confirm-external-data", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.confirm_external_data:
        raise SystemExit("Refusing to transmit student data without --confirm-external-data")
    load_env(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise SystemExit("OPENAI_API_KEY is not configured")
    if not args.input.exists():
        raise SystemExit(f"Input not found: {args.input}")
    if args.seed_prompt is not None and not args.seed_prompt.exists():
        raise SystemExit(f"Seed prompt not found: {args.seed_prompt}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or (
        PROJECT_ROOT / "outputs/gepa" / f"{args.input.stem}_{timestamp}"
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    gepa_run_dir = output_dir / "gepa_run"

    rows = read_jsonl(args.input)
    train_rows, val_rows, val_groups = choose_group_split(rows, args.validation_groups)
    seed_prompt = (
        args.seed_prompt.read_text(encoding="utf-8").strip()
        if args.seed_prompt is not None
        else DEFAULT_SEED_PROMPT
    )
    (output_dir / "seed_prompt.txt").write_text(seed_prompt + "\n", encoding="utf-8")

    client = OpenAI(max_retries=5, timeout=180.0)
    task_adapter = RoarsJudgeAdapter(
        client=client,
        model=args.task_model,
        reasoning_effort=args.task_reasoning,
        max_workers=args.max_workers,
        input_price_per_million=0.20,
        output_price_per_million=1.20,
    )
    reflection_lm = OpenAIReflectionLM(
        client=client,
        model=args.reflection_model,
        reasoning_effort=args.reflection_reasoning,
        max_output_tokens=4000,
        input_price_per_million=4.00,
        output_price_per_million=20.00,
    )

    manifest = {
        "created_at_utc": timestamp,
        "input": str(args.input.resolve()),
        "input_sha256": sha256(args.input),
        "seed_prompt": (
            str(args.seed_prompt.resolve()) if args.seed_prompt is not None else "built-in generic prompt"
        ),
        "seed_prompt_sha256": text_sha256(seed_prompt),
        "split": {
            "method": "whole-question-group holdout",
            "validation_groups": val_groups,
            "train_rows": len(train_rows),
            "validation_rows": len(val_rows),
            "train_label_counts": dict(sorted(Counter(row["target"] for row in train_rows).items())),
            "validation_label_counts": dict(sorted(Counter(row["target"] for row in val_rows).items())),
        },
        "task_model": args.task_model,
        "task_reasoning": args.task_reasoning,
        "reflection_model": args.reflection_model,
        "reflection_reasoning": args.reflection_reasoning,
        "max_metric_calls": args.max_metric_calls,
        "max_reflection_cost_usd": args.max_reflection_cost,
        "reflection_minibatch_size": args.reflection_minibatch_size,
        "cost_estimate_rates_usd_per_million_tokens": {
            "task_input": 0.20,
            "task_output": 1.20,
            "reflection_input": 4.00,
            "reflection_output": 20.00,
        },
        "seed": args.seed,
        "external_student_data_confirmed": True,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)

    result = gepa.optimize(
        seed_candidate={"system_prompt": seed_prompt},
        trainset=train_rows,
        valset=val_rows,
        adapter=task_adapter,
        reflection_lm=reflection_lm,
        reflection_minibatch_size=args.reflection_minibatch_size,
        max_metric_calls=args.max_metric_calls,
        max_reflection_cost=args.max_reflection_cost,
        cache_evaluation=True,
        use_merge=False,
        run_dir=str(gepa_run_dir),
        display_progress_bar=True,
        seed=args.seed,
    )

    best_candidate = result.best_candidate
    if not isinstance(best_candidate, dict):
        raise TypeError(f"Expected a candidate dictionary, got {type(best_candidate).__name__}")
    best_prompt = best_candidate["system_prompt"]
    (output_dir / "best_prompt.txt").write_text(best_prompt + "\n", encoding="utf-8")
    (output_dir / "gepa_result.json").write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    seed_eval = task_adapter.evaluate(val_rows, {"system_prompt": seed_prompt})
    best_eval = task_adapter.evaluate(val_rows, {"system_prompt": best_prompt})
    write_predictions(output_dir / "seed_validation_predictions.jsonl", val_rows, seed_eval)
    write_predictions(output_dir / "best_validation_predictions.jsonl", val_rows, best_eval)

    summary = {
        "best_candidate_index": result.best_idx,
        "num_candidates": result.num_candidates,
        "gepa_validation_score": result.val_aggregate_scores[result.best_idx],
        "gepa_total_metric_calls": result.total_metric_calls,
        "gepa_full_validation_evaluations": result.num_full_val_evals,
        "seed_validation": summarize_evaluation(val_rows, seed_eval),
        "best_validation": summarize_evaluation(val_rows, best_eval),
        "task_lm_usage": {
            "calls_including_final_comparison": task_adapter.calls,
            "input_tokens": task_adapter.total_tokens_in,
            "output_tokens": task_adapter.total_tokens_out,
            "estimated_cost_usd": task_adapter.total_cost,
        },
        "reflection_lm_usage": {
            "calls": reflection_lm.calls,
            "input_tokens": reflection_lm.total_tokens_in,
            "output_tokens": reflection_lm.total_tokens_out,
            "estimated_cost_usd": reflection_lm.total_cost,
        },
        "estimated_total_cost_usd": task_adapter.total_cost + reflection_lm.total_cost,
        "output_dir": str(output_dir.resolve()),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
