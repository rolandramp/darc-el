"""What the rows of a Ground Truth file mean, and the rows of an `.xlsx` one.

Layout rules (agreed with the author):
- one row per material;
- a row with a DOI starts a Document; the rows below it, up to the next DOI,
  belong to the same Document;
- a blank cell means the Document does not report that value;
- "not assessed" in every cell a Document has for a Property means that nobody looked.

`read_rows` holds these rules for every file format (`file_reader`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, BinaryIO

from infra.doi import normalize_doi
from pydantic import BaseModel, Field
from vocabulary import PROPERTY_QUANTITIES, Property, Quantity

from .models import DocumentGroundTruth, GroundTruth, MaterialRow

DOI_COLUMN = "doi"
MATERIAL_HEADER = "Material"
ECONOMIC_VIABILITY_HEADER = "Economic Viability"
# Adding a column to the spreadsheet with one of these headers makes its Property scorable
# without code changes.
QUANTITY_HEADERS: dict[Quantity, str] = {
    Quantity.OVERPOTENTIAL_MV: "Overpotential (mV)",
    Quantity.ACTIVATION_ENERGY_KJ_MOL: "Activation energy (kJ/mol)",
    Quantity.DURATION_H: "Stability test (h)",
    Quantity.CYCLES: "Stability test (CV cycles)",
    Quantity.PERFORMANCE_LOSS_PCT: "Performance loss (%)",
    Quantity.CATALYST_LOSS_PCT: "Catalyst loss (%)",
}
# In every cell a Document has for a Property: the Property was not assessed for it.
NOT_ASSESSED = "not assessed"
# The normalized headers, as `column_indexes` gives them.
MATERIAL_COLUMN = MATERIAL_HEADER.lower()
ECONOMIC_VIABILITY_COLUMN = ECONOMIC_VIABILITY_HEADER.lower()
QUANTITY_COLUMNS = {header.lower(): quantity for quantity, header in QUANTITY_HEADERS.items()}


class GroundTruthFileContent(BaseModel):
    """The Ground Truth in a file, and what only matters when reading the file."""

    ground_truth: GroundTruth
    orphan_rows: list[int] = Field(
        description="Rows with data above the first DOI row (1-based): left out."
    )

    @property
    def unparsed_cell_count(self) -> int:
        """Cells of the Ground Truth that are neither blank nor a number."""
        truth = self.ground_truth
        return sum(len(row.unparsed) for doi in truth.dois() for row in truth.materials(doi))


def _normalize_label(value: Any) -> str:
    return " ".join(str(value or "").split()).lower()


def _is_not_assessed(value: Any) -> bool:
    return _normalize_label(value) == NOT_ASSESSED


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _number(value: Any) -> float | str | None:
    """A float, the original text if it isn't a number, or None if blank."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text.replace(",", "."))
    except ValueError:
        return text
    # nan never equals itself, so it could not be compared with anything.
    return number if math.isfinite(number) else text


def column_indexes(header: Sequence[Any]) -> dict[str, int]:
    """Where each named column of the header row is, by its normalized name."""
    return {_normalize_label(name): index for index, name in enumerate(header) if name}


def read_rows(rows: list[tuple[Any, ...]], source: str) -> GroundTruthFileContent:
    """What the rows of a file say, by the layout rules above; the first row is the header."""
    label = source or "Ground Truth"
    if not any(_text(value) for row in rows for value in row):
        raise ValueError(f"{label}: the sheet is empty")
    header = column_indexes(rows[0])
    for required in (DOI_COLUMN, MATERIAL_COLUMN):
        if required not in header:
            raise ValueError(f"{label}: missing column {required!r}")

    quantity_columns = {q: header[h] for h, q in QUANTITY_COLUMNS.items() if h in header}
    economic_column = header.get(ECONOMIC_VIABILITY_COLUMN)
    property_columns = {
        prop: columns
        for prop, quantities in PROPERTY_QUANTITIES.items()
        if (columns := [quantity_columns[q] for q in quantities if q in quantity_columns])
    }
    if economic_column is not None:
        property_columns[Property.ECONOMIC_VIABILITY] = [economic_column]
    covered = set(property_columns)

    def cell(row: tuple[Any, ...], index: int | None) -> Any:
        return row[index] if index is not None and index < len(row) else None

    def value_cell(row: tuple[Any, ...], index: int | None) -> Any:
        value = cell(row, index)
        return None if _is_not_assessed(value) else value

    documents: dict[str, DocumentGroundTruth] = {}
    current: str | None = None
    orphans: list[int] = []
    for row_number, row in enumerate(rows[1:], start=2):
        if all(_text(value) is None for value in row):
            continue
        raw_doi = _text(cell(row, header[DOI_COLUMN]))
        if raw_doi:
            try:
                current = normalize_doi(raw_doi)
            except ValueError as exc:
                raise ValueError(f"{label}: row {row_number}: {exc}") from exc
            documents.setdefault(current, DocumentGroundTruth(covered_properties=covered))
        material_row = MaterialRow(
            material=_text(cell(row, header[MATERIAL_COLUMN])),
            economic_viability=_text(value_cell(row, economic_column)),
        )
        for quantity, index in quantity_columns.items():
            parsed = _number(value_cell(row, index))
            if isinstance(parsed, float):
                material_row.values[quantity] = parsed
            elif isinstance(parsed, str):
                material_row.unparsed[quantity] = parsed
        if current is None:
            orphans.append(row_number)
            continue
        document = documents[current]
        for prop, columns in property_columns.items():
            marks = {_is_not_assessed(cell(row, index)) for index in columns}
            if not document.materials and marks == {True}:
                document.covered_properties.discard(prop)
            # One rule for the whole Document: its first row says which.
            if marks != {prop not in document.covered_properties}:
                raise ValueError(
                    f"{label}: {current}: {NOT_ASSESSED!r} must stand in every "
                    f"row and column of {prop.value} or in none; row {row_number} differs"
                )
        document.materials.append(material_row)

    return GroundTruthFileContent(
        ground_truth=GroundTruth(source=source, documents=documents),
        orphan_rows=orphans,
    )


def parse_ground_truth_rows(rows: list[tuple[Any, ...]], source: str = "") -> GroundTruth:
    """Build the Ground Truth from spreadsheet rows; the first row is the header."""
    return read_rows(rows, source).ground_truth


def unify_line_breaks(text: str) -> str:
    """Every line break as "\\n", so that a cell reads the same from every format."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


# How a workbook holds a character that XML cannot (_x000B_), and the underscore of a text that
# looks like that (_x005F_x0041_). Only these are undone: openpyxl already undoes _x005F_ in the
# texts Excel saves, so any other _x0041_ was typed as it is.
_ESCAPED = re.compile(r"_x(00[01][0-9a-f]|005f|fff[ef])_", re.IGNORECASE)
_NOT_IN_XML = "\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff"
# These characters, and an underscore that would start such an escape once they are escaped.
_TO_ESCAPE = re.compile(
    f"[{_NOT_IN_XML}]|_(?=x[0-9a-f]{{4}}[_{_NOT_IN_XML}])",
    re.IGNORECASE,
)


def escape_for_workbook(text: str) -> str:
    """The text as a workbook cell holds it; `workbook_rows` undoes this."""
    return _TO_ESCAPE.sub(lambda found: f"_x{ord(found[0]):04X}_", text)


def _as_in_a_csv(value: Any) -> Any:
    """What a CSV of the sheet gives for the cell, where openpyxl gives something else."""
    if isinstance(value, bool):
        return str(value).upper()  # as English-language Excel writes it
    if isinstance(value, str):  # Excel stores a carriage return as an escape too
        return unify_line_breaks(_ESCAPED.sub(lambda found: chr(int(found[1], 16)), value))
    return value


def workbook_rows(file: BinaryIO) -> list[tuple[Any, ...]]:
    """The rows of the first sheet."""
    from openpyxl import load_workbook

    workbook = load_workbook(file, read_only=True, data_only=True)
    try:
        worksheet = workbook.worksheets[0]
        # Read what is there, not what the file says its size is: some writers get that wrong.
        worksheet.reset_dimensions()
        return [
            tuple(_as_in_a_csv(value) for value in row)
            for row in worksheet.iter_rows(values_only=True)
        ]
    finally:
        workbook.close()
