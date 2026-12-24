"""Chunk cutting: the cutters that turn the text of one Rendition page into Chunks.

`window` cuts overlapping character windows. `structure` cuts at headings, then between
paragraphs, then between sentences, and joins the pieces up to the size. Neither cuts a block of
values read from a figure, also when it is longer than the size. Its Chunks are slices of
the page, except the later parts of a table cut by row, which repeat its header.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Literal, NamedTuple

from corpus import figure_block_spans


class Piece(NamedTuple):
    """The text of one Chunk, and where on the page it starts."""

    start: int
    text: str


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Overlapping character windows, used to cut Rendition pages into Chunks."""
    return [piece.text for piece in cut_window(text, chunk_size, overlap)]


def cut_window(text: str, size: int, overlap: int) -> list[Piece]:
    normalized = text.strip()
    if not normalized:
        return []
    offset = len(text) - len(text.lstrip())
    blocks = figure_block_spans(normalized)
    pieces: list[Piece] = []
    start = 0
    length = len(normalized)
    while start < length:
        end = min(length, start + size)
        block = next((block for block in blocks if block[0] < end < block[1]), None)
        before_block = block is not None and block[0] > start
        if block:
            end = block[0] if before_block else block[1]
        window = normalized[start:end]
        piece = window.strip()
        if piece:
            stripped = len(window) - len(window.lstrip())
            pieces.append(Piece(offset + start + stripped, piece))
        if end >= length:
            break
        if before_block:
            start = end
            continue
        start = max(end - overlap, start + 1)
        start = next((after for first, after in blocks if first < start < after), start)
    return pieces


# -- The structure cutter -------------------------------------------------------------------------

# A Chunk filled less than this is filled up with a part of the next section or paragraph
# instead of being closed before it.
_MIN_FILL = 0.25
_MAX_HEADER_ROWS = 3

_HEADING = re.compile(r"#{1,6}[ \t]+\S")
_TABLE_TAG = re.compile(r"(?P<open><table\b)|(?P<close></table\s*>)|</tr\s*>", re.IGNORECASE)
_ROWSPAN = re.compile(r"rowspan\s*=\s*[\"']?(\d+)", re.IGNORECASE)

_NUMBER = r"\s*(?:[A-Z]?\d+|[IVX]+)\b"
_TABLE_LABEL = rf"[#*\s]*(?:supplementary\s+|extended\s+data\s+)?tab(?:le|\.){_NUMBER}"
_TABLE_CAPTION = re.compile(_TABLE_LABEL, re.IGNORECASE)
_BARE_TABLE_LABEL = re.compile(rf"{_TABLE_LABEL}[.:*\s]*\Z", re.IGNORECASE)
_FIGURE_CAPTION = re.compile(rf"[#*\s]*fig(?:ure|\.){_NUMBER}", re.IGNORECASE)
_SCHEME_CAPTION = re.compile(rf"[#*\s]*(?:scheme|chart){_NUMBER}", re.IGNORECASE)

# The end of a sentence: closing quotes, brackets and citations may follow the punctuation. A
# sentence doesn't start with a lower case letter.
_SENTENCE_END = re.compile(
    r"(?P<mark>[.!?])[\"'”’»)\]]*"
    r"(?:\^?\[[\d,;\s–−-]+\]|[⁰¹²³⁴⁵⁶⁷⁸⁹][⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺,–-]*)?"
    r"(?P<space>\s+)(?=[^\sa-z])"
)
_WORD_BEFORE = re.compile(r"[^\W_][\w.]*\Z")
# Case matters: "Al.", "Ca.", "Co." and "Cf." end a sentence with an element.
_ABBREVIATIONS = frozenset(
    "fig figs tab al vs eq eqs eqn eqns ref refs no nos vol pp sec sect ch cf ca approx resp "
    "e.g i.e viz Vs Fig Figs FIG Tab Eq Eqs Eqn Eqns Ref Refs No Nos Vol Sec Sect Ch Dr Prof St Inc "
    "Ltd".split()
)
_INITIALS = re.compile(r"(?:[A-Z]\.)*[A-Z]")
_LIST_NUMBER = re.compile(r"(?:\A|\n)[ \t]*(?:\d{1,2}\.)*\d{1,2}\Z")


class _Span(NamedTuple):
    start: int
    end: int


@dataclass(frozen=True)
class _Block:
    kind: Literal["heading", "text", "table"]
    span: _Span


class _Atom(NamedTuple):
    """The smallest piece cut whole: a sentence or a table. `paragraph` is where its paragraph
    starts; atoms of the same paragraph may overlap."""

    start: int
    end: int
    paragraph: int


@dataclass(frozen=True)
class _Element:
    """A paragraph, or a table with its caption, headings before it included. `body` is where
    it starts after the headings."""

    span: _Span
    body: int
    table: _Span | None = None


class _Table(NamedTuple):
    span: _Span
    row_ends: list[int]
    closing: int  # where its closing tag starts, or its end without one


def _read_table(text: str, start: int) -> _Table | None:
    """The table that opens at `start`; tables within it belong to its rows. One that is never
    closed ends with its last row before the next table."""
    depth = 0
    row_ends: list[int] = []
    unclosed: list[int] | None = None
    for tag in _TABLE_TAG.finditer(text, start):
        if tag["open"]:
            if depth == 1 and unclosed is None:
                unclosed = list(row_ends)
            depth += 1
        elif tag["close"]:
            depth -= 1
            if not depth:
                return _Table(_Span(start, tag.end()), row_ends, tag.start())
        elif depth == 1:
            row_ends.append(tag.end())
    row_ends = row_ends if unclosed is None else unclosed
    return _Table(_Span(start, row_ends[-1]), row_ends, row_ends[-1]) if row_ends else None


def _tables(text: str) -> Iterator[_Span]:
    position = 0
    while tag := _TABLE_TAG.search(text, position):
        table = _read_table(text, tag.start()) if tag["open"] else None
        if table:
            yield table.span
        position = table.span.end if table else tag.end()


def table_spans(text: str) -> list[tuple[int, int]]:
    return [tuple(table) for table in _tables(text)]


def is_caption(line: str) -> bool:
    """Whether the caption of a table, figure or scheme starts here."""
    return any(p.match(line) for p in (_TABLE_CAPTION, _FIGURE_CAPTION, _SCHEME_CAPTION))


class Heading(NamedTuple):
    start: int
    level: int
    text: str


def headings(text: str) -> list[Heading]:
    """The page's Markdown headings, as written."""
    found = []
    for block in _blocks(text):
        if block.kind == "heading":
            heading = text[slice(*block.span)]
            level = len(heading) - len(heading.lstrip("#"))
            found.append(Heading(block.span.start, level, heading))
    return found


def _text_blocks(text: str, start: int, end: int) -> Iterator[_Block]:
    """Headings, and paragraphs: lines up to a blank line or a heading."""
    paragraph: _Span | None = None
    position = start
    for line in text[start:end].split("\n"):
        content = line.strip()
        first = position + (line.index(content) if content else 0)
        position += len(line) + 1
        heading = _HEADING.match(content)
        if content and not heading:
            begin = paragraph.start if paragraph else first
            paragraph = _Span(begin, first + len(content))
            continue
        if paragraph:
            yield _Block("text", paragraph)
            paragraph = None
        if heading:
            yield _Block("heading", _Span(first, first + len(content)))
    if paragraph:
        yield _Block("text", paragraph)


def _blocks(text: str) -> list[_Block]:
    blocks: list[_Block] = []
    position = 0
    for table in _tables(text):
        blocks += _text_blocks(text, position, table.start)
        blocks.append(_Block("table", table))
        position = table.end
    return blocks + list(_text_blocks(text, position, len(text)))


def _captions(text: str, blocks: list[_Block]) -> dict[int, tuple[int, int]]:
    """For each table, by its number in `blocks`, the first and last block of it and its caption.

    A caption stands before its table, also as a label and a description in two paragraphs;
    without one there, a caption right after the table is taken. When every table of the page has
    one after it and the first has none before it, they all stand after.
    """

    def matches(number: int, pattern: re.Pattern[str]) -> bool:
        if not 0 <= number < len(blocks) or blocks[number].kind == "table":
            return False
        return bool(pattern.match(text[slice(*blocks[number].span)]))

    found: dict[int, tuple[int, int]] = {}
    tables = [number for number, block in enumerate(blocks) if block.kind == "table"]
    below = all(matches(number + 1, _TABLE_CAPTION) for number in tables)
    if below and not any(matches(n, _TABLE_CAPTION) for n in range(tables[0] if tables else 0)):
        return {number: (number, number + 1) for number in tables}
    for number in tables:
        first = number
        if matches(number - 1, _TABLE_CAPTION):
            first = number - 1
        elif matches(number - 2, _BARE_TABLE_LABEL) and blocks[number - 1].kind == "text":
            first = number - 2
        found[number] = (first, number)
    taken = {first for first, number in found.values() if first != number}
    for number, (first, _) in found.items():
        after = number + 1
        if first == number and after not in taken:
            if matches(after, _TABLE_CAPTION) or matches(after, _FIGURE_CAPTION):
                found[number] = (number, after)
    return found


def _sections(text: str) -> Iterator[list[_Element]]:
    """The elements of each section: its headings and what follows up to the next heading.

    The headings are part of the section's first element."""
    blocks = _blocks(text)
    captions = _captions(text, blocks)
    table_of = {first: (number, last) for number, (first, last) in captions.items()}
    section: list[_Element] = []
    heading: int | None = None
    number = 0
    while number < len(blocks):
        block = blocks[number]
        table_number, last = table_of.get(number, (None, number))
        if block.kind == "heading":
            if section:
                yield section
                section = []
            if heading is None:
                heading = block.span.start
        if block.kind != "heading" or table_number is not None:
            start = block.span.start if heading is None else heading
            table = blocks[table_number].span if table_number is not None else None
            section.append(_Element(_Span(start, blocks[last].span.end), block.span.start, table))
            heading = None
        number = last + 1
    if heading is not None:  # headings with nothing after them
        end = blocks[-1].span.end
        section.append(_Element(_Span(heading, end), end))
    if section:
        yield section


def _ends_sentence(text: str, paragraph: int, match: re.Match[str]) -> bool:
    if match["mark"] != ".":
        return True
    before = text[max(paragraph, match.start() - 40) : match.start()]
    if before[-1:].isdigit():
        following = text[match.end()]
        directly = match.start("space") == match.start() + 1
        # A decimal written with a space ("1. 52 V"), or the number of a heading or list item.
        return not (directly and following.isdigit()) and not _LIST_NUMBER.search(before)
    word = _WORD_BEFORE.search(before.rstrip("*_"))
    if not word:
        return True
    if word[0] in _ABBREVIATIONS:
        return False
    # An initial ("J. M. Smith"), unless a number before it makes it a unit ("1.81 V.").
    return not _INITIALS.fullmatch(word[0]) or bool(
        re.search(r"[\d°]\s*\Z", before[: word.start()])
    )


def _sentences(text: str, span: _Span, body: int) -> list[_Atom]:
    """The sentences of a paragraph. Headings before `body` are part of the first one."""
    atoms: list[_Atom] = []
    start = span.start
    whole = figure_block_spans(text)
    for match in _SENTENCE_END.finditer(text, span.start, span.end):
        if any(first < match.end() < after for first, after in whole):
            continue
        if body < match.end() < span.end and _ends_sentence(text, span.start, match):
            atoms.append(_Atom(start, match.start("space"), span.start))
            start = match.end()
    return [*atoms, _Atom(start, span.end, span.start)]


def _rows(text: str, table: _Span) -> list[_Span]:
    """The table's rows without its closing tag; the first holds the opening tag, the last
    whatever follows it."""
    read = _read_table(text, table.start)
    if not read or not read.row_ends:
        return []
    return [_Span(*ends) for ends in pairwise([table.start, *read.row_ends[:-1], read.closing])]


def _header_rows(text: str, rows: list[_Span]) -> int:
    """How many rows the header has: more than one when a cell of the first spans several."""
    if len(rows) < 2:
        return 0
    spans = [int(number) for number in _ROWSPAN.findall(text[slice(*rows[0])])]
    count = max(spans, default=1)
    return count if 1 <= count <= _MAX_HEADER_ROWS and count < len(rows) else 1


@dataclass
class _StructureCutter:
    text: str
    size: int
    overlap: int
    chunks: list[Piece] = field(default_factory=list)
    current: list[_Atom] = field(default_factory=list)

    def cut(self) -> list[Piece]:
        for section in _sections(self.text):
            if self._take(_Span(section[0].span.start, section[-1].span.end)):
                continue
            for element in section:
                if not self._take(element.span):
                    self._cut_element(element)
        self._close()
        return self.chunks

    def _close(self) -> None:
        if self.current:
            start = self.current[0].start
            self.chunks.append(Piece(start, self.text[start : self.current[-1].end]))
            self.current = []

    def _fits(self, start: int, end: int) -> bool:
        return end - start <= self.size

    def _take(self, span: _Span) -> bool:
        """Add the whole span to the Chunk, or to a new one unless this one is still small."""
        if self.current and not self._fits(self.current[0].start, span.end):
            if self.current[-1].end - self.current[0].start < self.size * _MIN_FILL:
                return False
            self._close()
        if not self._fits(*span):
            return False
        self.current.append(_Atom(*span, span.start))
        return True

    def _add(self, atom: _Atom) -> None:
        """Add an atom, closing the Chunk before it when there is no room."""
        if not self._fits(atom.start, atom.end):
            self._close()
            windows = cut_window(self.text[atom.start : atom.end], self.size, self.overlap)
            self.chunks += [Piece(atom.start + start, text) for start, text in windows]
            return
        if self.current and not self._fits(self.current[0].start, atom.end):
            repeated = [
                earlier
                for earlier in self.current[1:]
                if earlier.paragraph == atom.paragraph
                and self.current[-1].end - earlier.start <= self.overlap
                and self._fits(earlier.start, atom.end)
            ]
            self._close()
            self.current = repeated
        self.current.append(atom)

    def _add_sentences(self, span: _Span, body: int) -> None:
        first, *others = _sentences(self.text, span, body)
        if not self._fits(first.start, first.end) and span.start < body < first.end:
            # The first sentence leaves no room for its headings.
            headings = self.text[first.start : body].rstrip()
            self._add(_Atom(first.start, first.start + len(headings), first.start))
            first = first._replace(start=body)
        for atom in (first, *others):
            self._add(atom)

    def _cut_element(self, element: _Element) -> None:
        if element.table is None:
            self._add_sentences(element.span, element.body)
        elif self._fits(*element.span):
            self._add(_Atom(*element.span, element.span.start))
        elif self._fits(*element.table):
            self._add_around(element.span.start, element.table.start, element.body)
            self._add(_Atom(*element.table, element.table.start))
            self._add_around(element.table.end, element.span.end)
        else:
            self._cut_table(element, element.table)

    def _add_around(self, start: int, end: int, body: int = 0) -> None:
        """The headings and caption before a table, or the caption after it."""
        inside = self.text[start:end]
        if content := inside.strip():
            start += inside.index(content)
            self._add_sentences(_Span(start, start + len(content)), body)

    def _cut_table(self, element: _Element, table: _Span) -> None:
        """Cut an oversized table between its rows, each part with the header rows. A row longer
        than the size stays whole."""
        text, closing = self.text, "</table>"
        rows = _rows(text, table)
        if not rows:
            self._add_sentences(element.span, element.body)
            return
        count = _header_rows(text, rows)
        header = text[table.start : rows[count - 1].end] if count else ""
        body = [text[slice(*row)] for row in rows[count:]]
        start = element.span.start
        lead = text[start : table.start]
        if len(lead + header + body[0] + closing) > self.size:
            self._add_around(element.span.start, table.start, element.body)
            start, lead = table.start, ""
        self._close()
        part = lead + header
        added = 0
        for row in body:
            if added and len(part + row + closing) > self.size:
                self.chunks.append(Piece(start, part + closing))
                start = table.start
                part, added = header, 0
            part += row
            added += 1
        after = text[table.end : element.span.end]
        if len(part + closing + after) <= self.size:
            self.chunks.append(Piece(start, part + closing + after))
        else:
            self.chunks.append(Piece(start, part + closing))
            self._add_around(table.end, element.span.end)


def cut_structure(text: str, size: int, overlap: int) -> list[Piece]:
    """Pieces that follow the page's headings, paragraphs, sentences and tables."""
    return _StructureCutter(text, size, overlap).cut()


class Cutter(NamedTuple):
    """Cuts a page's text into pieces, given the size and the overlap. The revision is raised
    when a change to the code changes the Chunks."""

    cut: Callable[[str, int, int], list[Piece]]
    revision: int


CUTTERS = {"window": Cutter(cut_window, 1), "structure": Cutter(cut_structure, 1)}
