#!/usr/bin/env python3
"""
Build a reproducible ROARS results workbook from modality CSV outputs.

Outputs a single .xlsx with three tabs:
- summary_results
- per_class_results
- key_results
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from roars_pipeline import config

METRICS_DIR = config.EVAL_DIR
OUTPUT_PATH = config.WORKBOOK_PATH
DETAILED_FILE_PATTERN = re.compile(
    r"^(?P<dataset>.+)_llm_judge_metrics_detailed_(?P<condition>[^.]+)\.csv$"
)

KEY_RESULTS_MODEL_PREFIXES = ("gpt-", "qwen")
CONTEXT_PRIORITY = {"passage": 0, "fullstory": 1, "none": 2}
PROMPT_STYLE_PRIORITY = {"fewshot": 0, "zeroshot": 1, "": 2}


@dataclass(frozen=True)
class SummaryRow:
    run_id: str
    date: str
    dataset: str
    condition: str
    task: str
    model: str
    setup: str
    prompt_style: str
    context: str
    n: int
    p: float
    r: float
    f1: float
    qwk: float
    partial_f1: float | str
    notes: str
    selected_run_name: str


@dataclass(frozen=True)
class PerClassRow:
    run_id: str
    dataset: str
    condition: str
    task: str
    label: str
    support: int
    p: float
    r: float
    f1: float


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def parse_run_name(run_name: str) -> tuple[str, str, str, str]:
    model = run_name
    setup = run_name
    prompt_style = ""
    context = "none"

    qwen_match = re.match(r"^(qwen\d+)_", run_name)
    if qwen_match:
        model_token = qwen_match.group(1)
        remainder = run_name[len(model_token) + 1 :]
        setup_markers = [
            marker
            for marker in ("fewshot", "zeroshot")
            if marker in remainder.split("_")
        ]
        if setup_markers:
            marker = setup_markers[0]
            parts = remainder.split("_")
            marker_index = parts.index(marker)
            model_suffix = "-".join(parts[:marker_index])
            setup = "_".join(parts[marker_index:])
            family = model_token.replace("qwen", "Qwen")
            if model_token == "qwen36":
                family = "Qwen3.6"
            model = f"{family}-{model_suffix}" if model_suffix else family
        else:
            model = model_token.replace("qwen", "Qwen")
            setup = remainder
    elif run_name.startswith("qwen_"):
        model = "Qwen"
        setup = run_name[len("qwen_") :]
    elif run_name.startswith("gpt41_mini_"):
        model = "gpt-4.1-mini"
        setup = run_name[len("gpt41_mini_") :]
    elif run_name.startswith("gpt41_"):
        model = "gpt-4.1"
        setup = run_name[len("gpt41_") :]
    elif run_name.startswith("gpt4o_mini_"):
        model = "gpt-4o-mini"
        setup = run_name[len("gpt4o_mini_") :]
    elif run_name.startswith("gpt35_"):
        model = "gpt-3.5"
        setup = run_name[len("gpt35_") :]
    elif run_name.startswith("gpt4_"):
        model = "gpt-4"
        setup = run_name[len("gpt4_") :]

    if "fewshot" in run_name:
        prompt_style = "fewshot"
    elif "zeroshot" in run_name:
        prompt_style = "zeroshot"

    if "passage" in run_name:
        context = "passage"
    elif "fullstory" in run_name:
        context = "fullstory"

    return model, setup, prompt_style, context


def discover_metric_files(pattern: re.Pattern[str], metrics_dir: Path = METRICS_DIR) -> list[tuple[str, str, Path]]:
    matches: list[tuple[str, str, Path]] = []
    for path in sorted(metrics_dir.glob("*.csv")):
        matched = pattern.match(path.name)
        if not matched:
            continue
        matches.append((matched.group("dataset"), matched.group("condition"), path))
    return matches


def build_partial_f1_lookup(metrics_dir: Path = METRICS_DIR) -> dict[tuple[str, str, str, str], float]:
    lookup: dict[tuple[str, str, str, str], float] = {}
    for dataset, condition, path in discover_metric_files(DETAILED_FILE_PATTERN, metrics_dir):
        for row in load_csv_rows(path):
            if row["task"] != "3-class":
                continue
            partial_f1 = row.get("class_1_f1", "")
            if partial_f1 == "":
                continue
            lookup[(dataset, condition, row["run_name"], row["task"])] = float(partial_f1)
    return lookup


def normalize_dataset_name(dataset: str) -> str:
    return dataset


def build_summary_rows(metrics_dir: Path = METRICS_DIR) -> list[SummaryRow]:
    partial_lookup = build_partial_f1_lookup(metrics_dir)
    today = str(date.today())
    summary_rows: list[SummaryRow] = []

    for dataset, condition, path in discover_metric_files(DETAILED_FILE_PATTERN, metrics_dir):
        for row in load_csv_rows(path):
            model, setup, prompt_style, context = parse_run_name(row["run_name"])
            task = row["task"]
            run_id = f"{dataset.lower()}_{row['run_name']}_{condition}_{task}".replace("-", "_")
            partial_f1 = partial_lookup.get((dataset, condition, row["run_name"], task), "")

            summary_rows.append(
                SummaryRow(
                    run_id=run_id,
                    date=today,
                    dataset=normalize_dataset_name(dataset),
                    condition=condition,
                    task=task,
                    model=model,
                    setup=setup,
                    prompt_style=prompt_style,
                    context=context,
                    n=int(row["n_scored_rows"]),
                    p=float(row["precision_macro"]),
                    r=float(row["recall_macro"]),
                    f1=float(row["f1_macro"]),
                    qwk=float(row["kappa_score"]),
                    partial_f1=partial_f1,
                    notes="",
                    selected_run_name=row["run_name"],
                )
            )

    return sorted(
        summary_rows,
        key=lambda row: (row.dataset, row.task, row.model, row.condition, row.setup),
    )


def build_per_class_rows(metrics_dir: Path = METRICS_DIR) -> list[PerClassRow]:
    rows: list[PerClassRow] = []
    two_class_names = {"0": "incorrect", "1": "correct"}
    three_class_names = {"0": "incorrect", "1": "partial", "2": "correct"}

    for dataset, condition, path in discover_metric_files(DETAILED_FILE_PATTERN, metrics_dir):
        for row in load_csv_rows(path):
            labels = ["0", "1"] if row["task"] == "2-class" else ["0", "1", "2"]
            class_names = two_class_names if row["task"] == "2-class" else three_class_names
            run_id = f"{dataset.lower()}_{row['run_name']}_{condition}_{row['task']}".replace("-", "_")
            for label in labels:
                rows.append(
                    PerClassRow(
                        run_id=run_id,
                        dataset=normalize_dataset_name(dataset),
                        condition=condition,
                        task=row["task"],
                        label=class_names[label],
                        support=int(float(row[f"class_{label}_support"])),
                        p=float(row[f"class_{label}_precision"]),
                        r=float(row[f"class_{label}_recall"]),
                        f1=float(row[f"class_{label}_f1"]),
                    )
                )

    return sorted(rows, key=lambda row: (row.dataset, row.task, row.run_id, row.label))


def key_results_sort_key(row: SummaryRow) -> tuple[float, float, int, int, str]:
    return (
        -row.qwk,
        -row.f1,
        CONTEXT_PRIORITY.get(row.context, 99),
        PROMPT_STYLE_PRIORITY.get(row.prompt_style, 99),
        row.selected_run_name,
    )


def build_key_results_rows(summary_rows: Iterable[SummaryRow]) -> list[list[object]]:
    grouped: dict[tuple[str, str, str], list[SummaryRow]] = {}
    for row in summary_rows:
        if row.task != "3-class":
            continue
        if not row.model.lower().startswith(KEY_RESULTS_MODEL_PREFIXES):
            continue
        grouped.setdefault((row.dataset, row.condition, row.model), []).append(row)

    selected_rows: list[SummaryRow] = []
    for _, rows in sorted(grouped.items()):
        selected_rows.append(sorted(rows, key=key_results_sort_key)[0])

    selected_rows.sort(key=lambda row: (row.dataset, row.condition, row.model))

    return [
        [
            row.dataset,
            row.condition,
            row.model,
            row.selected_run_name,
            row.prompt_style,
            row.context,
            row.n,
            row.p,
            row.r,
            row.f1,
            row.qwk,
            row.partial_f1,
            row.notes,
        ]
        for row in selected_rows
    ]


def col_letter(column_index: int) -> str:
    letters = ""
    while column_index:
        column_index, remainder = divmod(column_index - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def compute_widths(rows: list[list[object]]) -> list[int]:
    widths: list[int] = []
    for column in zip(*rows):
        widths.append(min(max(max(len(str(value)) for value in column) + 2, 10), 28))
    return widths


def style_id_for_cell(
    row_index: int,
    value: object,
    *,
    numeric_decimals: int,
) -> int:
    if row_index == 1:
        return 1
    if isinstance(value, int):
        return 4
    if isinstance(value, float):
        if numeric_decimals == 2:
            return 3
        return 2
    return 0


def worksheet_xml(name: str, rows: list[list[object]], numeric_decimals: int) -> str:
    widths = compute_widths(rows)
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        '<sheetViews><sheetView workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        '<selection pane="bottomLeft" activeCell="A2" sqref="A2"/>'
        "</sheetView></sheetViews>",
        '<sheetFormatPr defaultRowHeight="15"/>',
        "<cols>",
    ]

    for index, width in enumerate(widths, start=1):
        parts.append(f'<col min="{index}" max="{index}" width="{width}" customWidth="1"/>')
    parts.append("</cols>")
    parts.append("<sheetData>")

    for row_index, row in enumerate(rows, start=1):
        parts.append(f'<row r="{row_index}">')
        for column_index, value in enumerate(row, start=1):
            cell_ref = f"{col_letter(column_index)}{row_index}"
            style_id = style_id_for_cell(row_index, value, numeric_decimals=numeric_decimals)
            style_attr = f' s="{style_id}"' if style_id else ""
            if value == "":
                parts.append(f'<c r="{cell_ref}"{style_attr}/>')
            elif isinstance(value, (int, float)):
                parts.append(f'<c r="{cell_ref}"{style_attr}><v>{value}</v></c>')
            else:
                parts.append(
                    f'<c r="{cell_ref}" t="inlineStr"{style_attr}>'
                    f"<is><t>{escape(str(value))}</t></is></c>"
                )
        parts.append("</row>")

    parts.extend(["</sheetData>", "</worksheet>"])
    return "".join(parts)


def workbook_xml(sheet_names: list[str]) -> str:
    sheet_entries = []
    for index, name in enumerate(sheet_names, start=1):
        sheet_entries.append(f'<sheet name="{escape(name)}" sheetId="{index}" r:id="rId{index}"/>')
    joined = "".join(sheet_entries)
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{joined}</sheets></workbook>"
    )


def workbook_rels_xml(sheet_count: int) -> str:
    relationships = []
    for index in range(1, sheet_count + 1):
        relationships.append(
            f'<Relationship Id="rId{index}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{index}.xml"/>'
        )
    relationships.append(
        f'<Relationship Id="rId{sheet_count + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{''.join(relationships)}</Relationships>"
    )


def styles_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="2">
    <numFmt numFmtId="164" formatCode="0.0000"/>
    <numFmt numFmtId="165" formatCode="0.00"/>
  </numFmts>
  <fonts count="2">
    <font><sz val="11"/><name val="Arial"/></font>
    <font><b/><sz val="11"/><name val="Arial"/></font>
  </fonts>
  <fills count="2">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
  </fills>
  <borders count="1">
    <border><left/><right/><top/><bottom/><diagonal/></border>
  </borders>
  <cellStyleXfs count="1">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
  </cellStyleXfs>
  <cellXfs count="5">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
    <xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>
    <xf numFmtId="164" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
    <xf numFmtId="165" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
  </cellXfs>
  <cellStyles count="1">
    <cellStyle name="Normal" xfId="0" builtinId="0"/>
  </cellStyles>
</styleSheet>"""


def content_types_xml(sheet_count: int) -> str:
    worksheet_overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{index}.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for index in range(1, sheet_count + 1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        f"{worksheet_overrides}"
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '<Override PartName="/docProps/core.xml" '
        'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '<Override PartName="/docProps/app.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        "</Types>"
    )


def package_rels_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""


def app_xml(sheet_names: list[str]) -> str:
    titles = "".join(f"<vt:lpstr>{escape(name)}</vt:lpstr>" for name in sheet_names)
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        "<Application>Codex</Application>"
        "<HeadingPairs><vt:vector size=\"2\" baseType=\"variant\">"
        "<vt:variant><vt:lpstr>Worksheets</vt:lpstr></vt:variant>"
        f"<vt:variant><vt:i4>{len(sheet_names)}</vt:i4></vt:variant>"
        "</vt:vector></HeadingPairs>"
        f"<TitlesOfParts><vt:vector size=\"{len(sheet_names)}\" baseType=\"lpstr\">{titles}</vt:vector></TitlesOfParts>"
        "</Properties>"
    )


def core_xml() -> str:
    today = str(date.today())
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        "<dc:title>ROARS Master Results</dc:title>"
        "<dc:creator>Codex</dc:creator>"
        "<cp:lastModifiedBy>Codex</cp:lastModifiedBy>"
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{today}T00:00:00Z</dcterms:created>'
        f'<dcterms:modified xsi:type="dcterms:W3CDTF">{today}T00:00:00Z</dcterms:modified>'
        "</cp:coreProperties>"
    )


def build_workbook(metrics_dir: Path = METRICS_DIR, output_path: Path = OUTPUT_PATH) -> None:
    summary_rows = build_summary_rows(metrics_dir)
    per_class_rows = build_per_class_rows(metrics_dir)
    key_results_rows = build_key_results_rows(summary_rows)

    summary_sheet = [
        [
            "run_id",
            "date",
            "dataset",
            "condition",
            "task",
            "model",
            "setup",
            "prompt_style",
            "context",
            "n",
            "p",
            "r",
            "f1",
            "qwk",
            "partial_f1",
            "notes",
        ]
    ] + [
        [
            row.run_id,
            row.date,
            row.dataset,
            row.condition,
            row.task,
            row.model,
            row.setup,
            row.prompt_style,
            row.context,
            row.n,
            row.p,
            row.r,
            row.f1,
            row.qwk,
            row.partial_f1,
            row.notes,
        ]
        for row in summary_rows
    ]

    per_class_sheet = [
        ["run_id", "dataset", "condition", "task", "class", "support", "p", "r", "f1"]
    ] + [
        [
            row.run_id,
            row.dataset,
            row.condition,
            row.task,
            row.label,
            row.support,
            row.p,
            row.r,
            row.f1,
        ]
        for row in per_class_rows
    ]

    key_results_sheet = [
        [
            "dataset",
            "condition",
            "model",
            "selected_run_name",
            "prompt_style",
            "context",
            "n",
            "p",
            "r",
            "f1",
            "qwk",
            "partial_f1",
            "notes",
        ]
    ] + key_results_rows

    sheets = [
        ("summary_results", summary_sheet, 4),
        ("per_class_results", per_class_sheet, 4),
        ("key_results", key_results_sheet, 2),
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output_path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types_xml(len(sheets)))
        archive.writestr("_rels/.rels", package_rels_xml())
        archive.writestr("xl/workbook.xml", workbook_xml([sheet[0] for sheet in sheets]))
        archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml(len(sheets)))
        archive.writestr("xl/styles.xml", styles_xml())
        for index, (_, rows, numeric_decimals) in enumerate(sheets, start=1):
            archive.writestr(
                f"xl/worksheets/sheet{index}.xml",
                worksheet_xml(f"sheet{index}", rows, numeric_decimals),
            )
        archive.writestr("docProps/app.xml", app_xml([sheet[0] for sheet in sheets]))
        archive.writestr("docProps/core.xml", core_xml())

    print(f"Wrote workbook to {output_path}")
    print(f"summary_results rows: {len(summary_sheet) - 1}")
    print(f"per_class_results rows: {len(per_class_sheet) - 1}")
    print(f"key_results rows: {len(key_results_sheet) - 1}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a results workbook from modality metric CSVs.")
    parser.add_argument("--input-dir", type=Path, default=METRICS_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Defaults to {OUTPUT_PATH} only when --input-dir is left at its default; "
        "required otherwise, to avoid silently overwriting the checked-in ROARS workbook.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output
    if output_path is None:
        if args.input_dir != METRICS_DIR:
            raise ValueError(
                f"--output must be specified explicitly when --input-dir is not the default ({METRICS_DIR})."
            )
        output_path = OUTPUT_PATH
    build_workbook(metrics_dir=args.input_dir, output_path=output_path)


if __name__ == "__main__":
    main()
