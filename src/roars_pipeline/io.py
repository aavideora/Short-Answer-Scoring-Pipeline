"""Shared table IO helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_table(input_path: Path) -> pd.DataFrame:
    # dtype=str + keep_default_na=False: read every cell as literal text, blank as "".
    # Without this, pandas infers numeric dtype for any column that mixes blanks with
    # digit-looking values (e.g. a label column with some rows scored and others not),
    # silently turning "0"/"1" into 0.0/1.0/NaN on read and breaking exact string
    # comparisons (label matching, few-shot lookups) throughout the pipeline.
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(input_path, dtype=str, keep_default_na=False)
    raise ValueError(f"Unsupported input format: {input_path.suffix}")


def write_table(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        return
    if suffix in {".xlsx", ".xls"}:
        df.to_excel(output_path, index=False)
        return
    raise ValueError(f"Unsupported output format: {output_path.suffix}")


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()

