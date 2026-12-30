"""Scoring the Figure Values of the `ocr_figures` Renditions against the Figure Reference Set."""

from __future__ import annotations

import io
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from decimal import Decimal
from typing import NamedTuple

from corpus import FigureReading, FigureValue, figure_reading_at, figures_read
from text_extraction import number_and_unit, tagged_figures
from vocabulary import Property

from .sample import Group, SampledFigure
from .workbook import RecordedFigure, RecordedValue, cell_text, image_name


class ValueVerdict(NamedTuple):
    """A recorded value, the value read for it, or both when their numbers are equal."""

    figure: SampledFigure
    recorded: RecordedValue | None
    read: FigureValue | None
    title: str = ""  # of the chart, as read
    # Only told when there are both.
    material: bool = False
    quantity: bool = False
    unit: bool = False

    @property
    def label(self) -> bool:
        return self.material and self.quantity

    @property
    def all_right(self) -> bool:
        return self.label and self.unit

    @property
    def verdict(self) -> str:
        if self.read is None:
            return "missed"
        if self.recorded is None:
            return "not in the figure"
        return "right" if self.all_right else "partly right"


class Scores(NamedTuple):
    figures: list[RecordedFigure]  # the scored ones
    not_found: list[int]  # figures that the Rendition does not have any more
    failed: list[int]  # figures that the OCR model could not read
    problems: dict[str, str]  # DOI -> why none of the Document's figures is scored
    verdicts: list[ValueVerdict]


# -- Comparing texts -----------------------------------------------------------------------------


def _same_spelling(text: str) -> str:
    """The text without what the same thing is written differently with: sub- and superscripts,
    LaTeX marks, dashes and case."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[\u2010-\u2015\u2212]", "-", text).replace("\u2206", "\u0394")
    text = re.sub(r"\s*(?:\|\||[\u2016\u2225])\s*", "||", text)  # Pt/C || RuO2
    return " ".join(re.sub(r"[$_^{}\\]", "", text).split())


def _same_unit(unit: str) -> str:
    """mV/dec, mV dec-1 and mV·dec⁻¹ give the same. Case stays: mW is not MW."""
    unit = re.sub(r"[\s·⋅*]", "", _same_spelling(unit))
    return re.sub(r"/([A-Za-z]+)(\d*)", lambda m: f"{m[1]}-{m[2] or 1}", unit)


_SINGLE_BAR = re.compile(r"(?<!\|)\|(?!\|)")  # a double one is an electrolyser: Pt/C || RuO2


def _spellings(recorded: str) -> list[str]:
    return [spelling for part in _SINGLE_BAR.split(recorded) if (spelling := part.strip())]


def _names(text: str, recorded: str, joined: str = "") -> bool:
    """Whether the text names what was recorded, on its own and with none of the characters
    `joined` next to it. When nothing was recorded, the figure names nothing that could be wrong."""
    text = _same_spelling(text).casefold()
    spellings = [re.escape(_same_spelling(s).casefold()) for s in _spellings(recorded)]
    return not spellings or any(
        re.search(rf"(?<![\w{joined}.]){spelling}(?![\w{joined}(]|\.\d)", text)
        if joined
        else re.search(rf"(?<!\w){spelling}(?!\w)", text)
        for spelling in spellings
    )


_JOINS_MATERIALS = r"@/+|\-"  # NiFe is not in Ce-NiFe, nor Co9S8 in Co9S8@Ni(OH)2


# 1.0E-4, 1.0 x 10^-4, 1.0 x 10\u207b\u2074 or 1.0 x 10-4, but not the product 3 x 100.
_POWER_OF_TEN = re.compile(
    r"(?:[eE]|[x\u00d7\u00b7]\s*10(?=[\^\-\u2070\u00b9\u00b2\u00b3\u2074-\u207b])\^?)"
    r"(?P<power>[-+\u207a\u207b]?[\d\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+)"
)


def _number_and_unit(value: str) -> tuple[Decimal, str] | None:
    parts = number_and_unit(value)
    if not parts:
        return None
    number, unit = parts
    unit = re.sub("[${}]", "", unit)
    if exponent := _POWER_OF_TEN.match(unit):
        digits = unicodedata.normalize("NFKC", exponent["power"]).replace("\u2212", "-")
        return number.scaleb(int(digits)), unit[exponent.end() :].strip()
    return number, unit


def _unit_is_right(recorded: str, unit: str, stated: str) -> bool:
    """`stated` is the label and title, which can hold the unit: E (mV), E [mV] or E / mV."""
    expected = {_same_unit(spelling) for spelling in _spellings(recorded)}
    if unit or not expected:
        return _same_unit(unit) in (expected or {""})
    units = re.findall(r"[(\[]([^()\[\]]*)[)\]]|\s/\s([^,;()\[\]]+)", stated)
    return any(_same_unit(text) in expected for found in units for text in found if text)


# -- Matching ------------------------------------------------------------------------------------


def _compare(
    figure: SampledFigure, recorded: RecordedValue, read: FigureValue, title: str
) -> ValueVerdict | None:
    """None when the numbers differ."""
    parts = _number_and_unit(read.value)
    if not parts or parts[0] != recorded.number:
        return None
    stated = f"{read.label} ; {title}"
    return ValueVerdict(
        figure,
        recorded,
        read,
        title,
        material=_names(stated, recorded.material, _JOINS_MATERIALS),
        quantity=_names(stated, recorded.quantity),
        unit=_unit_is_right(recorded.unit, parts[1], stated),
    )


def _judge(recorded: RecordedFigure, reading: FigureReading) -> list[ValueVerdict]:
    """Each value is matched at most once, the pairs that agree most first."""
    pairs = [
        (verdict, i, j)
        for i, value in enumerate(recorded.printed)
        for j, read in enumerate(reading.values)
        if (verdict := _compare(recorded.figure, value, read, reading.title))
    ]
    pairs.sort(key=lambda p: (-(p[0].material + p[0].quantity + p[0].unit), p[1], p[2]))
    matched: dict[int, ValueVerdict] = {}
    used: set[int] = set()
    for verdict, i, j in pairs:
        if i not in matched and j not in used:
            matched[i] = verdict
            used.add(j)
    return [
        matched.get(i) or ValueVerdict(recorded.figure, value, None)
        for i, value in enumerate(recorded.printed)
    ] + [
        ValueVerdict(recorded.figure, None, read, reading.title)
        for j, read in enumerate(reading.values)
        if j not in used
    ]


def score_figures(
    done: Iterable[RecordedFigure], renditions: Mapping[str, str], pdfs: Collection[str]
) -> Scores:
    """Score these figures against the Renditions, given by DOI. `pdfs` are the DOIs with a PDF."""
    readings = {doi: figures_read(markdown) for doi, markdown in renditions.items()}
    ends = {
        (doi, figure.page, figure.box): figure.end
        for doi, markdown in renditions.items()
        for figure in tagged_figures(markdown)
    }
    scores = Scores([], [], [], {}, [])
    for recorded in done:
        figure = recorded.figure
        if not (read := readings.get(figure.doi)):
            scores.problems[figure.doi] = (
                "no PDF"
                if figure.doi not in pdfs
                else "no Rendition"
                if figure.doi not in renditions
                else "figures not read"
            )
            continue
        if figure.id in read.failed:
            scores.failed.append(figure.number)
            continue
        end = ends.get((figure.doi, figure.page, figure.box))
        if end is None:
            scores.not_found.append(figure.number)
            continue
        scores.figures.append(recorded)
        scores.verdicts.extend(_judge(recorded, figure_reading_at(renditions[figure.doi], end)))
    return scores


# -- Output --------------------------------------------------------------------------------------

_TABLE = (
    "Figures",
    "Recorded",
    "Read",
    "Found",
    "Recall",
    "Precision",
    "Material",
    "Quantity",
    "Label",
    "Unit",
    "All right",
)


def _percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "-"


def _table_row(verdicts: list[ValueVerdict], figures: int, *, read_known: bool) -> list[str]:
    recorded = sum(v.recorded is not None for v in verdicts)
    read = sum(v.read is not None for v in verdicts)
    found = [v for v in verdicts if v.recorded and v.read]
    parts: list[Callable[[ValueVerdict], bool]] = [
        lambda v: v.material,
        lambda v: v.quantity,
        lambda v: v.label,
        lambda v: v.unit,
        lambda v: v.all_right,
    ]
    return [
        str(figures),
        str(recorded),
        str(read) if read_known else "-",
        str(len(found)),
        _percent(len(found), recorded),
        _percent(len(found), read) if read_known else "-",
        *(f"{sum(map(part, found))}/{len(found)}" for part in parts),
    ]


def scores_table(scores: Scores) -> str:
    """Found: recorded values whose number was read; the columns after Precision are out of those.
    What was read cannot be told per Property, so neither can the precision."""
    rows = {"All": _table_row(scores.verdicts, len(scores.figures), read_known=True)}
    for group in Group:
        rows[group.value] = _table_row(
            [v for v in scores.verdicts if v.figure.group == group],
            sum(f.figure.group == group for f in scores.figures),
            read_known=True,
        )
    for item in Property:
        about = [v for v in scores.verdicts if v.recorded and v.recorded.property == item]
        if about:
            figures = len({v.figure.number for v in about})
            rows[item.value] = _table_row(about, figures, read_known=False)
    width = max(map(len, rows)) + 2
    return "\n".join(
        name.ljust(width) + "".join(cell.rjust(11) for cell in cells)
        for name, cells in {"": _TABLE, **rows}.items()
    )


def estimated_line(scores: Scores) -> str:
    counts = Counter(v.property.value for f in scores.figures for v in f.estimated if v.property)
    found = ", ".join(f"{name} {count}" for name, count in sorted(counts.items())) or "none"
    return f"Estimated Readings, which ocr_figures never holds: {found}"


_VERDICT_COLUMNS = {
    "Figure": 8,
    "Image": 10,
    "DOI": 26,
    "Page": 6,
    "Group": 17,
    "Verdict": 17,
    "Material": 24,
    "Quantity": 24,
    "Value": 11,
    "Unit": 12,
    "Property": 20,
    "Title read": 40,
    "Label read": 40,
    "Value read": 20,
    "Material right": 14,
    "Quantity right": 14,
    "Unit right": 11,
    "All right": 11,
}


def verdicts_workbook(scores: Scores) -> bytes:
    """Every value with its verdict, to see what to improve. A workbook and no CSV: what Excel
    makes of a CSV depends on its language, down to a date for 1.12."""
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter

    def yes(right: bool, verdict: ValueVerdict) -> str:
        return ("yes" if right else "no") if verdict.recorded and verdict.read else ""

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Values"
    sheet.freeze_panes = "B2"
    sheet.append(list(_VERDICT_COLUMNS))
    for column, width in enumerate(_VERDICT_COLUMNS.values(), start=1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    for v in scores.verdicts:
        r = v.recorded
        sheet.append(
            [
                v.figure.number,
                image_name(v.figure.number),
                v.figure.doi,
                v.figure.page,
                v.figure.group.value,
                v.verdict,
                *((r.material, r.quantity, str(r.number), r.unit) if r else [""] * 4),
                r.property.value if r and r.property else "",
                *map(cell_text, (v.title, *(v.read or ("", "")))),
                yes(v.material, v),
                yes(v.quantity, v),
                yes(v.unit, v),
                yes(v.all_right, v),
            ]
        )
        for cell in sheet[sheet.max_row]:
            if cell.data_type == "f":  # a text that starts with "="
                cell.data_type = "s"
    sheet.auto_filter.ref = sheet.dimensions
    data = io.BytesIO()
    workbook.save(data)
    return data.getvalue()
