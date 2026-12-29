"""Write the Ground Truth as a file that `file_reader` reads back to the same Ground Truth."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping

from infra.errors import TooLarge
from vocabulary import PROPERTY_QUANTITIES, Property, Quantity

from .models import DocumentGroundTruth, MaterialRow
from .workbook import (
    DOI_COLUMN,
    ECONOMIC_VIABILITY_HEADER,
    MATERIAL_HEADER,
    NOT_ASSESSED,
    QUANTITY_HEADERS,
    escape_for_workbook,
)

# The most UTF-16 units that a workbook cell can hold: openpyxl cuts off longer texts, and Excel
# does not open a file with one.
_MAX_CELL_LENGTH = 32767

Cell = float | str | None


def _value(row: MaterialRow, quantity: Quantity) -> Cell:
    return row.values.get(quantity, row.unparsed.get(quantity))


def _number(value: float) -> str:
    """The shortest text that reads back as exactly this number."""
    return repr(value).removesuffix(".0")


def _rows(documents: Mapping[str, DocumentGroundTruth]) -> list[list[Cell]]:
    """The header row and one row per material, without the columns that nobody assessed."""
    assessed = {prop for document in documents.values() for prop in document.covered_properties}
    quantities = [
        (prop, quantity)
        for prop in Property
        if prop in assessed
        for quantity in PROPERTY_QUANTITIES[prop]
    ]
    economic = Property.ECONOMIC_VIABILITY in assessed
    header: list[Cell] = [DOI_COLUMN, MATERIAL_HEADER]
    header += [QUANTITY_HEADERS[quantity] for _, quantity in quantities]
    if economic:
        header.append(ECONOMIC_VIABILITY_HEADER)
    rows = [header]
    for doi, document in documents.items():
        covered = document.covered_properties
        for material in document.materials:
            # The DOI in every row: a material without a name and values would else be a blank
            # row, which an import skips.
            row: list[Cell] = [doi, material.material]
            row += [
                _value(material, quantity) if prop in covered else NOT_ASSESSED
                for prop, quantity in quantities
            ]
            if economic:
                assessed_here = Property.ECONOMIC_VIABILITY in covered
                row.append(material.economic_viability if assessed_here else NOT_ASSESSED)
            rows.append(row)
    return rows


def write_csv(documents: Mapping[str, DocumentGroundTruth]) -> bytes:
    """With a byte order mark, semicolons and decimal commas, as German-language Excel writes
    and opens a CSV."""
    text = io.StringIO()
    writer = csv.writer(text, delimiter=";")
    for row in _rows(documents):
        writer.writerow(
            [_number(cell).replace(".", ",") if isinstance(cell, float) else cell for cell in row]
        )
    return text.getvalue().encode("utf-8-sig")


def _workbook_text(value: str, doi: Cell) -> str:
    text = escape_for_workbook(value)
    length = len(text.encode("utf-16-le")) // 2
    if length > _MAX_CELL_LENGTH:
        raise TooLarge(
            f"{doi}: a text of {length} characters does not fit in an .xlsx cell, which holds "
            f"at most {_MAX_CELL_LENGTH}; download the CSV instead"
        )
    return text


def write_xlsx(documents: Mapping[str, DocumentGroundTruth]) -> bytes:
    """TooLarge, naming the Document, when a text does not fit in a cell."""
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Ground Truth"
    for row_number, row in enumerate(_rows(documents), start=1):
        for column, value in enumerate(row, start=1):
            if value is None:
                continue
            is_number = isinstance(value, float)
            text = _number(value) if is_number else _workbook_text(value, row[0])
            cell = sheet.cell(row_number, column, text)
            # openpyxl takes text that starts with "=" for a formula and "#N/A" for an error,
            # and rounds a float to 16 digits; as text it writes the number in full.
            cell.data_type = "n" if is_number else "s"
    data = io.BytesIO()
    workbook.save(data)
    return data.getvalue()
