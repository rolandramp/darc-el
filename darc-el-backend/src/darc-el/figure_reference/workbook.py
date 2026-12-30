"""The workbook of the Figure Reference Set: what a person fills in, and which figures it is about.

The group of a figure and whether it is held back are on a hidden sheet, since they tell what
the OCR model made of it.
"""

from __future__ import annotations

import io
import re
from collections.abc import Callable, Iterable
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple
from zipfile import BadZipFile

from vocabulary import Property

from .sample import Group, SampledFigure

SHEET, HELP_SHEET, SAMPLE_SHEET = "Figures", "How to", "Sample"
PRINTED, ESTIMATED = "printed", "estimated"
ROWS_PER_FIGURE = 5
MAX_KEY_FACTS = 3

# Column -> its width. The first five and the figure number are filled in beforehand.
_COLUMNS = {
    "Figure": 8,
    "Image": 10,
    "DOI": 26,
    "Page": 6,
    "Caption": 60,
    "Done": 7,
    "Kind": 11,
    "Material": 24,
    "Quantity": 24,
    "Value": 11,
    "Unit": 12,
    "Property": 20,
    "Key Fact": 60,
}
_SAMPLE_COLUMNS = ("Figure", "DOI", "Page", "Box", "Caption", "Group", "Held back")

_HELP = f"""\
Open the image of a figure and record what you see. Do not look at the ocr_figures text first.
One row per value. If a figure needs more rows, insert some below it; the figure number may stay empty.
When a figure is finished, put an x in Done, also when it has no values. Only done figures are scored.

Kind: "{PRINTED}" (or empty) for a number written in the figure as a value. The figure must
say what it is the value of: "T = 125 \u00b0C" counts, "1.0 M KOH" alone does not. Axis ticks and scale bars never do.
Kind: "{ESTIMATED}" for a value you read off a curve or an axis. Only for the four Properties; Property is then required.
Material: the sample or series the value belongs to. Empty when the figure names none.
Quantity: what is measured, in the figure's words, such as Overpotential or Tafel slope. Empty when the figure does not say. A printed value has at least one of Material and Quantity.
Value: only the number, without thousands separators: 1200, not 1,200. A decimal comma is fine: 222,7.
Unit: as in the figure, also when only the axis shows it. Empty when there is none.
Property: only when the value is about one of the four Properties.
Material, Quantity and Unit may give other spellings after a |, such as: Overpotential | \u03b7. A double bar, as in Pt/C || RuO2, stays part of the name.
Key Fact: what the figure shows about one of the four Properties, in a short sentence. One per row, at most {MAX_KEY_FACTS} per figure."""


class RecordedValue(NamedTuple):
    """A value that a person recorded for a figure, with the texts as they wrote them."""

    material: str
    quantity: str
    number: Decimal
    unit: str
    property: Property | None


class RecordedFigure(NamedTuple):
    figure: SampledFigure
    printed: list[RecordedValue]
    estimated: list[RecordedValue]
    key_facts: list[str]


class SheetMistakes(ValueError):
    """What to correct in the sheet, one line per mistake."""


class WorkbookDamaged(ValueError):
    """The file is no workbook that `sample` made, or a sheet or column of it is gone."""


def _load(path: Path, sheet: str, columns: Iterable[str]) -> Any:
    """The sheet, which has these columns. Read from memory, so the file can stay open in Excel."""
    from openpyxl import load_workbook

    try:
        workbook = load_workbook(io.BytesIO(path.read_bytes()))
    except (BadZipFile, KeyError) as exc:
        raise WorkbookDamaged(f"{path} is no Excel workbook: {exc}") from exc
    if sheet not in workbook.sheetnames:
        raise WorkbookDamaged(f'{path} has no sheet "{sheet}" any more')
    header = {cell.value for cell in workbook[sheet][1]}
    if gone := [name for name in columns if name not in header]:
        raise WorkbookDamaged(f'{path}: no column "{gone[0]}" in the sheet "{sheet}" any more')
    return workbook[sheet]


def cell_text(text: str) -> str:
    """The text without the control characters that a workbook cannot hold."""
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    return ILLEGAL_CHARACTERS_RE.sub("", text)


def new_workbook(sample: list[SampledFigure]) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = SHEET
    sheet.freeze_panes = "B2"
    letters = {name: get_column_letter(i) for i, name in enumerate(_COLUMNS, start=1)}
    sheet.append(list(_COLUMNS))
    for name, width in _COLUMNS.items():
        sheet[f"{letters[name]}1"].font = Font(bold=True)
        sheet.column_dimensions[letters[name]].width = width
    for figure in sample:
        sheet.append(
            [
                figure.number,
                image_name(figure.number),
                figure.doi,
                figure.page,
                cell_text(figure.caption),
            ]
        )
        sheet[f"{letters['Caption']}{sheet.max_row}"].alignment = Alignment(vertical="top")
        for _ in range(ROWS_PER_FIGURE - 1):
            sheet.append([figure.number])
    for row in range(2, sheet.max_row + 1):
        # As text, or Excel makes a date of 1.12 where the decimal sign is a comma.
        sheet[f"{letters['Value']}{row}"].number_format = "@"
    choices = {
        "Done": ["x"],
        "Kind": [PRINTED, ESTIMATED],
        "Property": [item.value for item in Property],
    }
    for name, allowed in choices.items():
        validation = DataValidation(
            type="list",
            formula1=f'"{",".join(allowed)}"',
            allow_blank=True,
            showErrorMessage=True,
        )
        validation.add(f"{letters[name]}2:{letters[name]}{sheet.max_row + 1000}")
        sheet.add_data_validation(validation)

    help_sheet = workbook.create_sheet(HELP_SHEET)
    for line in _HELP.splitlines():
        help_sheet.append([line])

    hidden = workbook.create_sheet(SAMPLE_SHEET)
    hidden.sheet_state = "hidden"
    hidden.append(_SAMPLE_COLUMNS)
    for figure in sample:
        hidden.append(
            (
                figure.number,
                figure.doi,
                figure.page,
                "_".join(map(str, figure.box)),
                cell_text(figure.caption),
                figure.group.value,
                "x" if figure.held_back else None,
            )
        )
    data = io.BytesIO()
    workbook.save(data)
    return data.getvalue()


def image_name(number: int) -> str:
    return f"{number:03}.png"


def read_sample(path: Path) -> list[SampledFigure]:
    """The figures the workbook is about."""
    rows = _load(path, SAMPLE_SHEET, _SAMPLE_COLUMNS).iter_rows(
        min_row=2, max_col=len(_SAMPLE_COLUMNS), values_only=True
    )
    return [
        SampledFigure(
            number=number,
            doi=doi,
            page=page,
            box=tuple(map(int, box.split("_"))),
            caption=caption or "",
            group=Group(group),
            held_back=bool(held_back),
        )
        for number, doi, page, box, caption, group, held_back in rows
    ]


_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_THOUSANDS = re.compile(r"[-+]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?")


def _number(text: str) -> Decimal:
    """ValueError when the text is not only a number, or 1,200 could mean two."""
    text = re.sub("[\u2212\u2013]", "-", text)
    if _THOUSANDS.fullmatch(text):
        raise ValueError
    text = text.replace(",", ".")
    if not _NUMBER.fullmatch(text):
        raise ValueError
    return Decimal(text)


def _read_value(
    row: dict[str, str], figure: RecordedFigure, mistake: Callable[[str], None]
) -> None:
    kind = row["Kind"] or PRINTED
    if kind not in (PRINTED, ESTIMATED):
        mistake(f'Kind is "{kind}", not {PRINTED} or {ESTIMATED}')
    about = None
    if row["Property"]:
        try:
            about = Property(row["Property"])
        except ValueError:
            mistake(f'Property is "{row["Property"]}", not one of the four')
    elif kind == ESTIMATED:
        mistake("an estimated value needs a Property")
    if kind == PRINTED and not (row["Material"] or row["Quantity"]):
        mistake("a printed value needs a Material or Quantity, or it is no value of the figure")
    try:
        number = _number(row["Value"])
    except ValueError:
        mistake(f'Value is "{row["Value"]}", not a number like 1200 or 222.7')
        return
    values = figure.estimated if kind == ESTIMATED else figure.printed
    values.append(RecordedValue(row["Material"], row["Quantity"], number, row["Unit"], about))


def read_recorded(path: Path) -> list[RecordedFigure]:
    """The figures that are done. SheetMistakes lists what is wrong in their rows, and rows of no
    figure; a figure that is not done may be unfinished."""
    recorded = {f.number: RecordedFigure(f, [], [], []) for f in read_sample(path)}
    done: set[int] = set()
    mistakes: list[tuple[int | None, str]] = []
    rows = _load(path, SHEET, _COLUMNS).iter_rows(values_only=True)
    header = next(rows)
    current: Any = None
    for row_number, cells in enumerate(rows, start=2):
        row = {
            name: "" if cell is None else str(cell).strip()
            for name, cell in zip(header, cells, strict=True)
        }
        current = row["Figure"] or current
        if not any(row[name] for name in list(_COLUMNS)[5:]):
            continue

        def mistake(text: str) -> None:
            mistakes.append((figure and figure.figure.number, f"Row {row_number}: {text}"))

        figure = recorded.get(int(current)) if str(current).isdigit() else None
        if figure is None:
            mistake(f"no figure {current} in this workbook")
            continue
        if row["Done"]:
            done.add(figure.figure.number)
        if row["Key Fact"]:
            figure.key_facts.append(row["Key Fact"])
            if len(figure.key_facts) == MAX_KEY_FACTS + 1:
                mistake(f"more than {MAX_KEY_FACTS} Key Facts for figure {current}")
        if not any(row[n] for n in ("Kind", "Material", "Quantity", "Value", "Unit", "Property")):
            continue
        _read_value(row, figure, mistake)
    if lines := [text for number, text in mistakes if number is None or number in done]:
        raise SheetMistakes("\n".join(lines))
    return [figure for number, figure in recorded.items() if number in done]
