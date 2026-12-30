"""Reading the figures of an OCR Rendition: finding them, and keeping the values printed in them.

The OCR model answers twice about each figure.
Chart parsing gives labelled values but also invents some and reads axis ticks as data. Plain OCR
gives the printed text. A value is kept only when the plain text shows its number and it is not a
tick; a figure that can't be decided keeps none.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterator
from decimal import Decimal
from itertools import combinations, groupby
from typing import Any, NamedTuple

from corpus import (
    TEXT_VERSION,
    FigureReading,
    FigureValue,
    figure_block,
    figures_read,
    page_starts,
    with_frontmatter,
)
from infra.llm import is_answer_timeout

from .models import FigureCounts

# A number of its own: not part of a formula (Pt3Ti), an exponent (cm-2, 10^16) or a range (0.05-0.6).
_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_PRINTED_NUMBER = re.compile(rf"(?<![\w.^-]){_NUMBER}(?![\d^]|\.\d|-\d)")
# A value of the chart: one number, perhaps with a sign of approximation before and a unit after.
_VALUE = re.compile(rf"[~≈<>≤≥=\s]*(?P<number>{_NUMBER})(?P<unit>(?![\d.^]).*)", re.DOTALL)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_MINUS = re.compile(r"[−–‐‑]")
# The scale bar of a microscope image, for which the model makes up a label.
_LENGTH = re.compile(rf"{_NUMBER}\s?(?:nm|[uµμ]m|mm|Å)(?!\w)")
_NOT_PRINTED = "None"  # what the prompt asks for when the chart has no title


class _Pairs(list):
    """A JSON object as its (key, value) pairs: the model repeats keys, and a dict would keep only
    the last value of each."""


class _Candidate(NamedTuple):
    value: FigureValue
    number: Decimal


def _plain(text: str) -> str:
    return " ".join(_THOUSANDS.sub("", _MINUS.sub("-", text)).split())


def _leaves(node: Any, labels: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], str]]:
    if isinstance(node, _Pairs):
        for key, value in node:
            yield from _leaves(value, (*labels, key))
    elif isinstance(node, list):
        for value in node:
            yield from _leaves(value, labels)
    elif isinstance(node, str):
        yield labels, node


def number_and_unit(value: str) -> tuple[Decimal, str] | None:
    """The number of a chart's value, and what is written after it; None when it is no number."""
    match = _VALUE.fullmatch(value)
    return (Decimal(match["number"]), match["unit"].strip()) if match else None


def _candidate(labels: tuple[str, ...], text: str) -> _Candidate | None:
    """A value of the chart, when it is a number. The model often repeats it as its own label."""
    text = _plain(text)
    parts = number_and_unit(text)
    if not parts:
        return None
    names = [name for name in map(_plain, labels) if name and name != text]
    value = FigureValue(label=", ".join(names), value=text)
    return _Candidate(value, parts[0])


def has_numbers(plain: str) -> bool:
    """Whether the plain text shows a number that could be a value."""
    return bool(_PRINTED_NUMBER.search(_data_text(_plain(plain), set())))


def _ticks(numbers: set[Decimal]) -> set[Decimal]:
    """The numbers in a series of three or more, evenly spaced or each ten times the last (a log
    axis), and 0, where axes start or end."""
    ticks = {number for number in numbers if number == 0}
    for number in numbers:
        series = {number, 10 * number, 100 * number}
        if series <= numbers:
            ticks |= series
    for first, last in combinations(numbers, 2):
        middle = (first + last) / 2
        if middle in numbers:
            ticks |= {first, middle, last}
    return ticks


def _data_text(plain: str, labels: set[str]) -> str:
    """The printed text without scale bars and the labels that hold a number, like "2.5 kHz"."""
    for label in sorted(labels, key=len, reverse=True):
        if re.search(r"\d", label) and not re.fullmatch(_NUMBER, label):
            plain = plain.replace(label, " ; ")
    return _LENGTH.sub(" ; ", plain)


def _printed_with_unit(value: str, plain: str) -> bool:
    return re.search(rf"(?<![\w.^-]){re.escape(value)}(?!\w)", plain) is not None


def read_chart(answer: str, plain: str) -> FigureReading:
    """The values of the chart parsing `answer` that the image's `plain` text shows."""
    try:
        chart = json.loads(answer, object_pairs_hook=_Pairs, parse_int=str, parse_float=str)
    except ValueError:
        return FigureReading()
    if not isinstance(chart, _Pairs):
        return FigureReading()
    leaves = [leaf for key, value in chart if key == "values" for leaf in _leaves(value)]
    candidates = [candidate for leaf in leaves if (candidate := _candidate(*leaf))]
    plain = _data_text(_plain(plain), {_plain(name) for names, _ in leaves for name in names})
    printed = Counter(map(Decimal, _PRINTED_NUMBER.findall(plain)))
    if {number for _, number in candidates} & _ticks(set(printed)):
        return FigureReading()

    used = Counter(number for _, number in candidates)
    shown = [c for c in candidates if used[c.number] <= printed[c.number]]
    mostly_estimates = 2 * len(shown) < len(candidates)
    values: list[FigureValue] = []
    for (label, text), number in shown:
        has_unit = not re.fullmatch(_NUMBER, text)
        with_unit = has_unit and _printed_with_unit(text, plain)
        if label and (with_unit or not mostly_estimates):
            if has_unit and not with_unit:
                text = str(number)
            values.append(FigureValue(label=label, value=text))
    title = next((v for k, v in chart if k == "title" and isinstance(v, str)), "")
    title = "" if title == _NOT_PRINTED else " ".join(title.split())
    return FigureReading(title=title, values=values)


# -- The figures of a Rendition ------------------------------------------------------------------

_IMAGE_TAG = re.compile(r"<img\s[^>]*?bbox_(\d+)_(\d+)_(\d+)_(\d+)[^>]*>")


class Figure(NamedTuple):
    """A figure that the OCR tagged."""

    page: int
    box: tuple[int, int, int, int]
    end: int  # of its image tag, in the Markdown

    @property
    def id(self) -> str:
        return f"{self.page}:{'_'.join(map(str, self.box))}"


def tagged_figures(markdown: str) -> list[Figure]:
    """The figures in reading order. A tag whose box is empty is none."""
    starts = page_starts(markdown)
    figures = []
    for tag in _IMAGE_TAG.finditer(markdown):
        page = max((s for s in starts if s[0] < tag.start()), default=None)
        left, top, right, bottom = (min(int(number), 1000) for number in tag.groups())
        if page and left < right and top < bottom:
            figures.append(Figure(page[1], (left, top, right, bottom), tag.end()))
    return figures


def server_unreachable(error: Exception) -> bool:
    """True when the OCR server can't be reached, so every later file or figure would fail too. A
    slow answer is a problem of the one file or figure."""
    from openai import APIConnectionError

    return isinstance(error, (ConnectionError, APIConnectionError)) and not is_answer_timeout(error)


def add_figure_values(
    ocr: Any,
    data: bytes,
    markdown: str,
    before_figure: Callable[[int, int], None] = lambda number, total: None,
) -> tuple[str, FigureCounts]:
    """The OCR Rendition with the values of the figures not read yet, and what it now holds.

    `ocr` is an OcrService, `data` the PDF. A figure that can't be read is noted in the
    frontmatter, to be tried again next time; an unreachable server raises. So does whatever
    `before_figure(number, total)` raises, to stop.
    """
    earlier = figures_read(markdown)
    figures = [f for f in tagged_figures(markdown) if earlier is None or f.id in earlier.failed]
    blocks: list[tuple[int, str]] = []
    failed: list[str] = []
    values = earlier.values if earlier else 0
    number = 0
    for page, on_page in groupby(figures, key=lambda figure: figure.page):
        on_page = list(on_page)
        try:
            images = ocr.crop_figures(data, page, [figure.box for figure in on_page])
        except Exception:
            images = [None] * len(on_page)
        for figure, image in zip(on_page, images, strict=True):
            number += 1
            before_figure(number, len(figures))
            if image is None:
                failed.append(figure.id)
                continue
            try:
                reading = ocr.read_figure(image)
            except Exception as error:
                if server_unreachable(error):
                    raise
                failed.append(figure.id)
                continue
            values += len(reading.values)
            blocks.append((figure.end, figure_block(reading)))

    for end, block in reversed(blocks):
        markdown = markdown[:end] + block + markdown[end:]
    counts = FigureCounts(
        read=(earlier.read if earlier else 0) + len(blocks), values=values, failed=len(failed)
    )
    markdown = with_frontmatter(
        markdown,
        text_version=TEXT_VERSION,
        figures_read=counts.read,
        figure_values=counts.values,
        figures_failed=failed or None,
    )
    return markdown, counts
