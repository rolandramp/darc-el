"""Read the Ground Truth in an import file, whatever its format.

The extension picks a reader, which only turns the bytes into rows; `workbook.read_rows` says
what the rows mean, so every format follows the same rules.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .workbook import (
    DOI_COLUMN,
    MATERIAL_COLUMN,
    GroundTruthFileContent,
    column_indexes,
    read_rows,
    unify_line_breaks,
    workbook_rows,
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# A cell may be as long as the file: by default `csv` refuses one over 131,072 characters, which
# an .xlsx may hold and a CSV download then does too. Holds for the whole process.
csv.field_size_limit(MAX_UPLOAD_BYTES)


def _xlsx_rows(data: bytes) -> list[tuple[Any, ...]]:
    try:
        return workbook_rows(io.BytesIO(data))
    except Exception as exc:  # openpyxl has no error of its own for "this is no workbook"
        raise ValueError(f"not an .xlsx workbook that can be read: {exc}") from exc


def _required_columns_in(header: Sequence[Any]) -> set[str]:
    return {DOI_COLUMN, MATERIAL_COLUMN} & column_indexes(header).keys()


def _delimiter(text: str) -> str:
    """A semicolon, as German-language Excel writes, when it sets a required column apart in
    the header row; else a comma."""
    header = next(csv.reader(io.StringIO(text), delimiter=";"), [])
    return ";" if _required_columns_in(header) else ","


def _csv_rows(data: bytes) -> list[tuple[Any, ...]]:
    try:
        text = unify_line_breaks(data.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise ValueError('not UTF-8; in Excel, save it as "CSV UTF-8"') from exc
    try:
        delimiter = _delimiter(text)
        # strict: a quote that is never closed would swallow the rest of the file.
        reader = csv.reader(io.StringIO(text), delimiter=delimiter, strict=True)
        rows = [tuple(row) for row in reader]
    except csv.Error as exc:
        raise ValueError(f"not a readable CSV: {exc}") from exc
    if not rows or len(_required_columns_in(rows[0])) < 2:
        return rows  # read_rows says what is missing
    for row_number, row in enumerate(rows, start=1):
        # The sign of a separator in a cell without quotes, which moves the values after it
        # into the wrong columns.
        if any(value.strip() for value in row[len(rows[0]) :]):
            raise ValueError(
                f"row {row_number} has more cells than the header row; "
                f"a cell that holds a {delimiter!r} must stand in double quotes"
            )
    return rows


_READERS = {".xlsx": _xlsx_rows, ".csv": _csv_rows}


def read_ground_truth_file(file_name: str, data: bytes) -> GroundTruthFileContent:
    """The Ground Truth in the file, and what of it was left out or is not a number.

    ValueError, naming the file and the reason, when it cannot be read in full."""
    reader = _READERS.get(Path(file_name).suffix.lower())
    if reader is None:
        raise ValueError(f"{file_name}: a Ground Truth file must be .xlsx or .csv")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"{file_name}: larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    if not data:
        raise ValueError(f"{file_name}: the file is empty")
    try:
        rows = reader(data)
    except ValueError as exc:
        raise ValueError(f"{file_name}: {exc}") from exc
    return read_rows(rows, source=file_name)
