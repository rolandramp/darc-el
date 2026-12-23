"""The `context` option of a Chunk version: the paper's title and the section, embedded before a
Chunk's text but never stored with it.

Raise `CONTEXT_REVISION` when a change alters the embedded text.
"""

from __future__ import annotations

import re

from corpus import RenditionDocument
from vocabulary import Rendition

from .chunks import Heading, headings

CONTEXT_REVISION = 1

# What Word and publishers' tools leave in a PDF's title: "Microsoft Word - paper.docx", and with
# fewer words than this "No Job Name" or "ja5b07788 1..10".
_WORD_TITLE = re.compile(r"\AMicrosoft Word - |\.docx?\Z", re.IGNORECASE)
_FEWEST_TITLE_WORDS = 4


def _plain(heading: str) -> str:
    """Without Markdown and footnote marks."""
    return " ".join(re.sub(r"\A#+|[*†‡]", "", heading).split())


def _headings(text: str, rendition: Rendition) -> list[Heading]:
    """pypdf writes no headings; a "#" there is a misread "©"."""
    return [] if rendition is Rendition.PYPDF else headings(text)


def _title_headings(document: RenditionDocument) -> list[str]:
    """The first level-1 heading and those directly after it: a title may be cut in two."""
    for page in document.pages:
        title: list[str] = []
        end = 0
        for heading in _headings(page.text, document.rendition):
            if title and (heading.level > 1 or page.text[end : heading.start].strip()):
                break
            if heading.level == 1:
                title.append(_plain(heading.text))
                end = heading.start + len(heading.text)
        if title:
            return title
    return []


def _title_of_pdf(document: RenditionDocument) -> str | None:
    title = _WORD_TITLE.sub("", document.pdf_title or "").strip()
    words = [word for word in title.split() if word.isalpha()]
    return title if len(words) >= _FEWEST_TITLE_WORDS else None


class Context:
    """Follows the sections of a Document, page by page."""

    def __init__(self, document: RenditionDocument) -> None:
        self._rendition = document.rendition
        self._title_headings = _title_headings(document)
        self._title = " ".join(self._title_headings) or _title_of_pdf(document)
        self._section: str | None = None  # the one the last page ended in
        self._text = ""
        self._headings: list[Heading] = []

    def next_page(self, text: str) -> None:
        if self._headings:
            self._section = _plain(self._headings[-1].text)
        self._text, self._headings = text, _headings(text, self._rendition)

    def for_chunk_at(self, start: int) -> str:
        """The context of a Chunk that starts there on the current page: headings it starts with
        count, later ones don't. Empty when neither title nor section is known."""
        section, end = self._section, start
        for heading in self._headings:
            if heading.start > start and self._text[end : heading.start].strip():
                break
            section = _plain(heading.text)
            end = max(start, heading.start + len(heading.text))
        if section in self._title_headings:
            section = None
        return ", ".join(part for part in (self._title, section) if part)
