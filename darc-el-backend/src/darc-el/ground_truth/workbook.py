"""Load the hand-made Ground Truth spreadsheet.

Layout rules (agreed with the author):
- one row per material;
- a row with a DOI starts a Document; the rows below it, up to the next DOI,
  belong to the same Document;
- a blank cell means the Document does not report that value.

The workbook lives at one fixed path (`GROUND_TRUTH_PATH`); the file and its previous version are in `workbook_file`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from infra.doi import normalize_doi
from pydantic import BaseModel, Field
from vocabulary import PROPERTY_QUANTITIES, Property, Quantity

from .models import DocumentGroundTruth, GroundTruth, MaterialRow

GROUND_TRUTH_PATH_ENV = "GROUND_TRUTH_PATH"
DEFAULT_GROUND_TRUTH_PATH = "/app/data/ground_truth/ground_truth.xlsx"

DOI_COLUMN = "doi"
MATERIAL_COLUMN = "material"
ECONOMIC_VIABILITY_COLUMN = "economic viability"
# Normalized header -> Quantity. Adding a column to the spreadsheet with one of
# these headers makes its Property scorable without code changes.
QUANTITY_COLUMNS: dict[str, Quantity] = {
    "overpotential (mv)": Quantity.OVERPOTENTIAL_MV,
    "activation energy (kj/mol)": Quantity.ACTIVATION_ENERGY_KJ_MOL,
    "stability test (h)": Quantity.DURATION_H,
    "stability test (cv cycles)": Quantity.CYCLES,
    "performance loss (%)": Quantity.PERFORMANCE_LOSS_PCT,
    "catalyst loss (%)": Quantity.CATALYST_LOSS_PCT,
}


def resolve_ground_truth_path() -> Path:
    return Path(os.getenv(GROUND_TRUTH_PATH_ENV, "").strip() or DEFAULT_GROUND_TRUTH_PATH)


class WorkbookContent(BaseModel):
    """The Ground Truth in a workbook, and what only matters when reading the file."""

    ground_truth: GroundTruth
    covered_properties: set[Property] = Field(description="The Properties it has columns for.")
    orphan_rows: list[int] = Field(
        description="Rows with data above the first DOI row (1-based): left out."
    )


def _normalize_header(value: Any) -> str:
    return " ".join(str(value or "").split()).lower()


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _number(value: Any) -> float | str | None:
    """A float, the original text if it isn't a number, or None if blank."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return text


def _read_rows(rows: list[tuple[Any, ...]], source: str) -> WorkbookContent:
    if not rows:
        raise ValueError(f"{source or 'Ground Truth'}: the sheet is empty")
    header = {_normalize_header(name): index for index, name in enumerate(rows[0]) if name}
    for required in (DOI_COLUMN, MATERIAL_COLUMN):
        if required not in header:
            raise ValueError(f"{source or 'Ground Truth'}: missing column {required!r}")

    quantity_columns = {q: header[h] for h, q in QUANTITY_COLUMNS.items() if h in header}
    economic_column = header.get(ECONOMIC_VIABILITY_COLUMN)
    covered = {
        prop
        for prop, quantities in PROPERTY_QUANTITIES.items()
        if any(q in quantity_columns for q in quantities)
    }
    if economic_column is not None:
        covered.add(Property.ECONOMIC_VIABILITY)

    def cell(row: tuple[Any, ...], index: int | None) -> Any:
        return row[index] if index is not None and index < len(row) else None

    documents: dict[str, DocumentGroundTruth] = {}
    current: str | None = None
    orphans: list[int] = []
    for row_number, row in enumerate(rows[1:], start=2):
        if all(_text(value) is None for value in row):
            continue
        raw_doi = _text(cell(row, header[DOI_COLUMN]))
        if raw_doi:
            current = normalize_doi(raw_doi)
            documents.setdefault(current, DocumentGroundTruth(covered_properties=covered))
        material_row = MaterialRow(
            material=_text(cell(row, header[MATERIAL_COLUMN])),
            economic_viability=_text(cell(row, economic_column)),
        )
        for quantity, index in quantity_columns.items():
            parsed = _number(cell(row, index))
            if isinstance(parsed, float):
                material_row.values[quantity] = parsed
            elif isinstance(parsed, str):
                material_row.unparsed[quantity] = parsed
        if current is None:
            orphans.append(row_number)
            continue
        documents[current].materials.append(material_row)

    return WorkbookContent(
        ground_truth=GroundTruth(source=source, documents=documents),
        covered_properties=covered,
        orphan_rows=orphans,
    )


def parse_ground_truth_rows(rows: list[tuple[Any, ...]], source: str = "") -> GroundTruth:
    """Build the Ground Truth from spreadsheet rows; the first row is the header."""
    return _read_rows(rows, source).ground_truth


def read_workbook(path: str | Path, sheet: str | None = None) -> WorkbookContent:
    from openpyxl import load_workbook

    path = Path(path)
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        worksheet = workbook[sheet] if sheet else workbook.worksheets[0]
        rows = [tuple(row) for row in worksheet.iter_rows(values_only=True)]
    finally:
        workbook.close()
    return _read_rows(rows, source=str(path))


def load_ground_truth(path: str | Path, sheet: str | None = None) -> GroundTruth:
    return read_workbook(path, sheet).ground_truth
