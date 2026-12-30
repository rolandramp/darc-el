"""Drawing the figures of the Figure Reference Set from the `ocr_figures` Renditions."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping
from enum import Enum
from typing import NamedTuple

from corpus import figure_reading_at
from text_extraction import Figure, tagged_figures


class Group(str, Enum):
    """Why a figure is in the sample."""

    KEPT = "kept values"  # its Rendition holds Figure Values
    CAPTION = "property caption"  # it holds none, but the caption suggests a Property
    OTHER = "other"


# How many figures of each group are drawn, and how many of those are held back.
SIZES = {Group.KEPT: (40, 8), Group.CAPTION: (40, 8), Group.OTHER: (20, 4)}

_CAPTION = re.compile(
    r"^[ \t*#]*(?:(?:Supplementary|Extended Data)[ ])?(?:Fig(?:ure)?\b|Scheme\b)"
    r".*(?:\n(?!\s*\n|\s*<).*)*",
    re.IGNORECASE | re.MULTILINE,
)
# A caption with one of these may belong to a figure that shows one of the four Properties.
_SUGGESTS_PROPERTY = re.compile(
    r"overpotential|polari[sz]ation curve|\bLSV|activation energ|arrhenius|stabilit|durab"
    r"|degradation|chronopot|chronoamp|\bcycles\b|\bcosts?\b|\bprices?\b",
    re.IGNORECASE,
)


class SampledFigure(NamedTuple):
    number: int  # in the workbook and of its image
    doi: str
    page: int
    box: tuple[int, int, int, int]
    caption: str
    group: Group
    held_back: bool


class SampleTooSmall(ValueError):
    """The Renditions hold too few figures of a group."""


def _caption(markdown: str, figure: Figure) -> str:
    """The first caption after the figure on its page, or else the last one before it."""
    start = markdown.rfind("\n## Page ", 0, figure.end)
    end = markdown.find("\n## Page ", figure.end)
    page = markdown[start : None if end < 0 else end]
    captions = list(_CAPTION.finditer(page))
    if not captions:
        return ""
    after = [caption for caption in captions if caption.start() >= figure.end - start]
    return " ".join((after[0] if after else captions[-1])[0].split())


def draw_sample(renditions: Mapping[str, str], seed: int) -> list[SampledFigure]:
    """The sample from the Renditions, given by DOI. The same ones and seed give the same.

    The figures are in random order, so their numbers tell nothing about their group.
    """
    candidates: dict[Group, list[tuple[str, Figure, str]]] = {group: [] for group in Group}
    for doi, markdown in sorted(renditions.items()):
        for figure in tagged_figures(markdown):
            caption = _caption(markdown, figure)
            if figure_reading_at(markdown, figure.end).values:
                group = Group.KEPT
            else:
                group = Group.CAPTION if _SUGGESTS_PROPERTY.search(caption) else Group.OTHER
            candidates[group].append((doi, figure, caption))

    chance = random.Random(seed)
    drawn = []
    for group, (size, held_back) in SIZES.items():
        if len(candidates[group]) < size:
            raise SampleTooSmall(
                f'Only {len(candidates[group])} figures in the group "{group.value}", '
                f"{size} are needed."
            )
        for index, figure in enumerate(chance.sample(candidates[group], size)):
            drawn.append((*figure, group, index < held_back))
    chance.shuffle(drawn)
    return [
        SampledFigure(number, doi, figure.page, figure.box, caption, group, held_back)
        for number, (doi, figure, caption, group, held_back) in enumerate(drawn, start=1)
    ]
