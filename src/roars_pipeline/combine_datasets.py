#!/usr/bin/env python3
"""
Combine ROARS.csv with one or more additional ROARS-schema datasets (e.g. the
celerai conversion) into a single scoring input.

The datasets don't need identical columns -- each dataset's columns that the
others lack are simply left blank on the other rows (pd.concat semantics).
A `dataset_source` column is added so downstream analysis can filter or
group by origin, since some columns carry different meaning across datasets
(e.g. ROARS's `modality` is written/spoken; the celerai dataset's `modality`
is the ASR/transcript source).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from roars_pipeline import config
from roars_pipeline.io import read_table, write_table

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "converted" / "roars_and_celerai_combined.csv"
DEFAULT_EXTRA = [
    ("celerai", PROJECT_ROOT / "outputs" / "converted" / "celerai_roars_format.csv"),
]

UNNAMED_COLUMN_RE = re.compile(r"^Unnamed: \d+$")


def load_dataset(path: Path, source_name: str) -> pd.DataFrame:
    df = read_table(path)
    empty_unnamed = [c for c in df.columns if UNNAMED_COLUMN_RE.match(c) and df[c].isna().all()]
    df = df.drop(columns=empty_unnamed)
    df["dataset_source"] = source_name
    return df


def parse_extra_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"--extra must be NAME=PATH, got: {value!r}")
    name, path = value.split("=", 1)
    return name.strip(), Path(path.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roars-input", type=Path, default=config.DATASET_PATH)
    parser.add_argument("--roars-source-name", default="roars")
    parser.add_argument(
        "--extra",
        action="append",
        type=parse_extra_arg,
        default=None,
        metavar="NAME=PATH",
        help="Additional dataset to combine, e.g. celerai=outputs/converted/celerai_roars_format.csv. "
        "Repeatable. Defaults to the celerai conversion output.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extras = args.extra if args.extra is not None else DEFAULT_EXTRA

    frames = [load_dataset(args.roars_input, args.roars_source_name)]
    print(f"Loaded {len(frames[0])} rows from {args.roars_input} (dataset_source={args.roars_source_name})")

    for name, path in extras:
        if not path.exists():
            raise FileNotFoundError(f"Extra dataset not found: {path}")
        df = load_dataset(path, name)
        print(f"Loaded {len(df)} rows from {path} (dataset_source={name})")
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    write_table(combined, args.output)

    print(f"\nCombined rows: {len(combined)}")
    print(f"Combined columns: {list(combined.columns)}")
    print(f"Written to: {args.output}")
    print("\nRows per dataset_source:")
    print(combined["dataset_source"].value_counts().to_string())


if __name__ == "__main__":
    main()
