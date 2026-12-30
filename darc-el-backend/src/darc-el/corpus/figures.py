"""Values read from figures, as a Markdown Rendition holds them: a marked block after the figure's
image tag. Text Extraction writes it; Indexing keeps it whole and Analysis tells evidence that was
found only there."""

from __future__ import annotations

import re
from typing import NamedTuple

_OPEN, _CLOSE = "<figure-values>", "</figure-values>"
_BLOCK = re.compile(rf"{_OPEN}\n.*?\n{_CLOSE}", re.DOTALL)
_BEFORE = "\n\n"
_TITLE = "Chart title: "
# A Chunk can start with a block, without what was put before it.
_ADDED = re.compile(f"(?:{_BEFORE})?{_BLOCK.pattern}", re.DOTALL)


class FigureValue(NamedTuple):
    label: str
    value: str


class FigureReading(NamedTuple):
    """What was read from one figure."""

    title: str = ""
    values: list[FigureValue] = []


def _line(text: str) -> str:
    return " ".join(text.replace(_CLOSE, "").replace(_OPEN, "").split())


def figure_block(reading: FigureReading) -> str:
    """What to put right after the image tag: "" without values. Every line has a prefix, so none
    can be taken for a heading of the paper."""
    if not reading.values:
        return ""
    title = [f"{_TITLE}{_line(reading.title)}"] if reading.title else []
    values = [f"- {_line(value.label)}: {_line(value.value)}" for value in reading.values]
    return _BEFORE + "\n".join([_OPEN, *title, *values, _CLOSE])


def figure_block_spans(text: str) -> list[tuple[int, int]]:
    return [match.span() for match in _BLOCK.finditer(text)]


def without_figure_blocks(text: str) -> str:
    """The text as it was before figures were read."""
    return _ADDED.sub("", text)


def figure_reading_at(text: str, position: int) -> FigureReading:
    """The reading in the block that starts at `position`, right after an image tag; an empty one
    when there is none."""
    block = _ADDED.match(text, position)
    if not block:
        return FigureReading()
    title, values = "", []
    for line in block[0].splitlines():
        if line.startswith(_TITLE):
            title = line.removeprefix(_TITLE)
        elif line.startswith("- "):
            label, _, value = line.removeprefix("- ").rpartition(": ")
            values.append(FigureValue(label, value))
    return FigureReading(title, values)
