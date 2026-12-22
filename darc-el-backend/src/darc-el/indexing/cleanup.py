"""The `cleanup` option of a Chunk version: lines repeated on the pages' edges, and references that
the shared back matter cut (`corpus.cut_back_matter`) didn't find, are left out before cutting.

It keeps what it is not sure about. Tables, captions, images, values read from figures and panel labels always stay, and so
does everything before the references. Raise `CLEANUP_REVISION` when a change alters its result.
"""

from __future__ import annotations

import re
from collections import defaultdict
from itertools import chain, takewhile
from typing import NamedTuple

from corpus import Page, figure_block_spans

from .chunks import is_caption, table_spans

CLEANUP_REVISION = 1

# -- Repeated lines -------------------------------------------------------------------------------

_EDGE_LINES = 6  # how many lines at the top and at the bottom may be a header or footer
_REPEATED_ON = 3  # pages
_DIGITS = re.compile(r"\d+")
_LETTERS = re.compile(r"[^\W\d_]")
# A line with a number and fewer letters than this may be a value ("310 mV"): it only goes when its
# number counts with the pages, and nothing but repeated lines is between it and the edge.
_FEW_LETTERS = 6
_LABEL_LETTERS = 2  # "(a)" is a panel label


class _Line(NamedTuple):
    number: int  # in the page
    text: str
    key: str  # its text without what may differ between pages


def _edges(text: str) -> list[list[_Line]]:
    """The lines at the top and at the bottom of a page, from the edge inwards, that could be a
    header or footer: no further than a table, a caption or values read from a figure."""
    lines: list[tuple[_Line, bool]] = []
    kept = table_spans(text) + figure_block_spans(text)
    position = 0
    for number, line in enumerate(text.split("\n")):
        end = position + len(line)
        if content := line.strip():
            key = " ".join(_DIGITS.sub("0", content).split())
            is_kept = any(start < end and position < stop for start, stop in kept)
            lines.append((_Line(number, content, key), is_kept or is_caption(content)))
        position = end + 1
    return [
        [line for line, _ in takewhile(lambda item: not item[1], edge)]
        for edge in (lines[:_EDGE_LINES], lines[: -_EDGE_LINES - 1 : -1])
    ]


def _may_repeat(text: str) -> bool:
    if "<img" in text:
        return False
    return len(_LETTERS.findall(text)) > _LABEL_LETTERS


def _page_offsets(page: Page, line: _Line) -> set[int]:
    return {int(number) - page.number for number in _DIGITS.findall(line.text)}


def _without_repeated_lines(pages: list[Page]) -> list[Page]:
    edges = [_edges(page.text) for page in pages]
    pages_with: dict[str, set[int]] = defaultdict(set)
    pages_counting: dict[tuple[str, int], set[int]] = defaultdict(set)
    for page, lines in zip(pages, edges, strict=True):
        for line in chain(*lines):
            pages_with[line.key].add(page.number)
            for offset in _page_offsets(page, line):
                pages_counting[line.key, offset].add(page.number)

    def repeated_lines(page: Page, edge: list[_Line]) -> set[int]:
        repeated: set[int] = set()
        at_edge = True  # only repeated lines so far
        for line in edge:
            if _DIGITS.search(line.text) and len(_LETTERS.findall(line.text)) < _FEW_LETTERS:
                is_repeated = at_edge and any(
                    len(pages_counting[line.key, offset]) >= _REPEATED_ON
                    for offset in _page_offsets(page, line)
                )
            else:
                is_repeated = _may_repeat(line.text) and len(pages_with[line.key]) >= _REPEATED_ON
            if is_repeated:
                repeated.add(line.number)
            else:
                at_edge = False
        return repeated

    cleaned: list[Page] = []
    for page, lines in zip(pages, edges, strict=True):
        repeated = set().union(*(repeated_lines(page, edge) for edge in lines))
        text = page.text
        if repeated:
            kept = [t for n, t in enumerate(text.split("\n")) if n not in repeated]
            text = re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", "\n".join(kept)).strip()
        cleaned.append(Page(number=page.number, text=text))
    return cleaned


# -- References without a usable heading ----------------------------------------------------------

# At the start of a line; also after a full stop or the heading, for text that pypdf wrote without line breaks.
_ENTRY = re.compile(
    r"(?:^|(?:(?<=\.)|(?<=references))[ \t])[ \t]*(?:(?P<open>[\[(])[ \t]*(?P<bracketed>\d[\d \t]{0,5})[\])]|(?P<plain>\d{1,3})\.[ \t])",
    re.IGNORECASE | re.MULTILINE,
)
_YEAR = re.compile(r"(?<!\d)(?:1 ?9|2 ?0) ?\d ?\d(?!\d)")
_LAST_HEADING = re.compile(
    r"(?:\A|\n|(?<=\.)[ \t])\W*(?:references|notes and references|references and notes)\W*\Z",
    re.IGNORECASE,
)
_LONGEST_ENTRY = 900  # characters, up to the next entry or the end of the Document
_FEWEST_ENTRIES = 5
_MOST_MISSING = 2  # numbers in a row
_WITH_YEAR = 0.6  # of the entries


class _Entry(NamedTuple):
    start: int
    number: int
    form: str


def _entries(text: str) -> list[_Entry]:
    entries = []
    for match in _ENTRY.finditer(text):
        number = int("".join((match["bracketed"] or match["plain"]).split()))
        if number < 1000:  # not a year
            entries.append(_Entry(match.start(), number, match["open"] or "."))
    return entries


def _references_start(text: str) -> int | None:
    """Where the numbered entries that run up to the end of the text start. The run is followed
    backwards, and ends before a table, a caption or a text too long for an entry."""
    entries = _entries(text)
    barriers = [start for start, _ in table_spans(text) + figure_block_spans(text)]
    barriers += [line.start() for line in re.finditer(r"^.+$", text, re.M) if is_caption(line[0])]

    def adjoins(entry: _Entry, end: int) -> bool:
        return end - entry.start <= _LONGEST_ENTRY and not any(
            entry.start <= barrier < end for barrier in barriers
        )

    def run_to(last: int) -> list[_Entry]:
        run = [entries[last]]
        position = last
        while True:
            following = run[-1]
            before = [
                (following.number - entry.number, position - number, number)
                for number, entry in enumerate(entries[:position])
                if entry.form == following.form
                and 1 <= following.number - entry.number <= _MOST_MISSING + 1
                and adjoins(entry, following.start)
            ]
            if not before:
                return run
            position = min(before)[2]
            run.append(entries[position])

    runs = [run_to(n) for n, entry in enumerate(entries) if adjoins(entry, len(text))]
    run = max(runs, key=len, default=[])
    if len(run) < _FEWEST_ENTRIES:
        return None
    ends = [len(text), *(entry.start for entry in run)]
    with_year = sum(
        bool(_YEAR.search(text, entry.start, end)) for entry, end in zip(run, ends, strict=False)
    )
    return run[-1].start if with_year >= _WITH_YEAR * len(run) else None


def _without_references(pages: list[Page]) -> list[Page]:
    start = _references_start("\n".join(page.text for page in pages))
    if start is None:
        return pages
    kept: list[Page] = []
    left = start
    for page in pages:
        if left <= 0:
            break
        kept.append(Page(number=page.number, text=page.text[:left].rstrip()))
        left -= len(page.text) + 1
    # Their heading may be alone at the end of the page before.
    kept[-1:] = [Page(number=p.number, text=_LAST_HEADING.sub("", p.text)) for p in kept[-1:]]
    return kept


def clean_pages(pages: list[Page], references_cut: bool) -> list[Page]:
    """The pages without repeated headers and footers and, unless they are cut already, without
    references."""
    pages = _without_repeated_lines(pages)
    return pages if references_cut else _without_references(pages)
