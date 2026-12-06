#!/usr/bin/env python3
"""Validate a configurable V3 GEPA dataset plan without making LLM calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


FIELDS = ("condition", "train_file", "eval_file", "train_gepa", "evaluate")
CONDITION_RE = re.compile(r"[a-z0-9][a-z0-9_]*\Z")
TRUE_VALUES = {"1", "true", "yes", "y"}
FALSE_VALUES = {"0", "false", "no", "n"}
MISSING_PATH_VALUES = {"", "-"}


def parse_bool(value: str, field: str, condition: str) -> bool:
    normalized = value.strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    raise ValueError(
        f"{condition}: {field} must be one of yes/no, true/false, or 1/0; got {value!r}"
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_input(data_root: Path, value: str, field: str, condition: str) -> Path | None:
    if value.strip() in MISSING_PATH_VALUES:
        return None
    relative = Path(value.strip())
    if relative.is_absolute():
        raise ValueError(f"{condition}: {field} must be relative to --data-root")
    resolved = (data_root / relative).resolve()
    try:
        resolved.relative_to(data_root)
    except ValueError as exc:
        raise ValueError(f"{condition}: {field} escapes --data-root: {value!r}") from exc
    return resolved


def read_jsonl(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Missing JSONL file: {path}")
    labels: Counter[int] = Counter()
    identities: set[tuple[str, str]] = set()
    rows = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            missing = {"user", "target", "student", "group_key"} - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_number} is missing {sorted(missing)}")
            if not str(row["user"]).strip():
                raise ValueError(f"{path}:{line_number} has an empty user field")
            student = str(row["student"]).strip()
            group_key = str(row["group_key"]).strip()
            if not student or not group_key:
                raise ValueError(
                    f"{path}:{line_number} requires nonempty student and group_key values"
                )
            try:
                target = int(row["target"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number} has a noninteger target") from exc
            if target not in {0, 1, 2}:
                raise ValueError(f"{path}:{line_number} has invalid target {target!r}")
            identity = (student, group_key)
            if identity in identities:
                raise ValueError(
                    f"{path}:{line_number} duplicates student/group_key {identity!r}"
                )
            identities.add(identity)
            labels[target] += 1
            rows += 1
    if rows == 0:
        raise ValueError(f"No examples found in {path}")
    return {
        "path": str(path),
        "sha256": sha256(path),
        "rows": rows,
        "label_counts": {str(label): labels[label] for label in (0, 1, 2)},
        "identities": identities,
    }


def load_config(config_path: Path, data_root: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    data_root = data_root.resolve()
    if not config_path.is_file():
        raise ValueError(f"Missing condition config: {config_path}")
    meaningful_lines = [
        line for line in config_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not meaningful_lines:
        raise ValueError(f"No condition rows are configured in {config_path}")
    reader = csv.DictReader(meaningful_lines, delimiter="\t")
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ValueError(
            "Condition config header must be exactly: " + "\t".join(FIELDS)
        )

    conditions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row_number, row in enumerate(reader, start=2):
        condition = (row.get("condition") or "").strip()
        if not CONDITION_RE.fullmatch(condition):
            raise ValueError(
                f"Config row {row_number}: condition must match [a-z0-9][a-z0-9_]*"
            )
        if condition in seen:
            raise ValueError(f"Duplicate condition in config: {condition}")
        seen.add(condition)
        train_gepa = parse_bool(row["train_gepa"], "train_gepa", condition)
        evaluate = parse_bool(row["evaluate"], "evaluate", condition)
        if not train_gepa and not evaluate:
            raise ValueError(
                f"{condition}: select at least one of train_gepa or evaluate"
            )
        train_path = resolve_input(data_root, row["train_file"], "train_file", condition)
        eval_path = resolve_input(data_root, row["eval_file"], "eval_file", condition)
        if train_gepa and train_path is None:
            raise ValueError(f"{condition}: train_gepa=yes requires train_file")
        if evaluate and eval_path is None:
            raise ValueError(f"{condition}: evaluate=yes requires eval_file")

        train_info = read_jsonl(train_path) if train_path is not None else None
        eval_info = read_jsonl(eval_path) if eval_path is not None else None
        if train_info and eval_info:
            overlap = train_info["identities"] & eval_info["identities"]
            if overlap:
                example = sorted(overlap)[0]
                raise ValueError(
                    f"{condition}: train/eval overlap contains {len(overlap)} "
                    f"student/group_key pairs; example {example!r}"
                )
        for info in (train_info, eval_info):
            if info is not None:
                info.pop("identities")
        conditions.append(
            {
                "condition": condition,
                "train_gepa": train_gepa,
                "evaluate": evaluate,
                "train": train_info,
                "eval": eval_info,
            }
        )

    if not conditions:
        raise ValueError(f"No condition rows are configured in {config_path}")
    if not any(item["train_gepa"] for item in conditions):
        raise ValueError("At least one condition must set train_gepa=yes")
    if not any(item["evaluate"] for item in conditions):
        raise ValueError("At least one condition must set evaluate=yes")
    return {
        "schema_version": 1,
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "data_root": str(data_root),
        "conditions": conditions,
        "training_conditions": [
            item["condition"] for item in conditions if item["train_gepa"]
        ],
        "evaluation_conditions": [
            item["condition"] for item in conditions if item["evaluate"]
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path)
    parser.add_argument(
        "--emit-plan",
        action="store_true",
        help="Print tab-separated condition/path/selection rows for the shell runner.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    data_root = args.data_root.resolve()
    if not data_root.is_dir():
        raise SystemExit(f"Missing data root: {data_root}")
    try:
        manifest = load_config(config_path, data_root)
    except ValueError as exc:
        raise SystemExit(f"V3 preflight failed: {exc}") from exc
    if args.manifest_out:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.emit_plan:
        for item in manifest["conditions"]:
            print(
                "\t".join(
                    [
                        item["condition"],
                        item["train"]["path"] if item["train"] else "-",
                        item["eval"]["path"] if item["eval"] else "-",
                        "1" if item["train_gepa"] else "0",
                        "1" if item["evaluate"] else "0",
                    ]
                )
            )
    else:
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
