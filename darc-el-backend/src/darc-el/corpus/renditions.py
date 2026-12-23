"""Reading Markdown Renditions, and where each one lives. Only this module knows their folders."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from infra.doi import doi_from_file_stem, normalize_doi
from pydantic import BaseModel, Field
from vocabulary import Rendition

_PAGE_HEADING = re.compile(r"^## Page (\d+)\s*$", re.MULTILINE)
# A line that is only "References", "Notes and references" or "Acknowledgements",
# optionally as a Markdown heading or numbered. Both Renditions write it like this.
_BACK_MATTER_HEADING = re.compile(
    r"^[ \t]*(?:#+[ \t]*)?(?:[0-9.]+[ \t]*)?"
    r"(?:references|notes and references|references and notes|acknowledge?ments?)"
    r"[ \t]*:?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

# Written to the frontmatter as `text_version` by Text Extraction. A Rendition without it is from
# before the text was part of a Finding's identity, and has no text hash.
TEXT_VERSION = 2
_TEXT_VERSION_KEY = re.compile(r"^text_version:[ \t]*\d+[ \t]*$", re.MULTILINE)
# How many pages the PDF has.
_PAGE_COUNT_KEY = re.compile(r"^page_count:[ \t]*(\d+)[ \t]*$", re.MULTILINE)
# The title in the PDF's metadata, as a JSON string. Only pypdf writes it.
_TITLE_KEY = re.compile(r'^title:[ \t]*(".*")[ \t]*$', re.MULTILINE)
# How many values read from figures the text holds.
_FIGURE_VALUES_KEY = re.compile(r"^figure_values:[ \t]*(\d+)[ \t]*$", re.MULTILINE)

# How many figures were read, and which of them could not be.
_FIGURES_READ_KEY = re.compile(r"^figures_read:[ \t]*(\d+)[ \t]*$", re.MULTILINE)
_FIGURES_FAILED_KEY = re.compile(r"^figures_failed:[ \t]*(\[.*\])[ \t]*$", re.MULTILINE)

# Only in an `ocr_figures` text: the body hash of the `ocr` text it was made from.
_OCR_TEXT_KEY = re.compile(r'^ocr_text:[ \t]*(".*")[ \t]*$', re.MULTILINE)

# Below the extracted folder. A file directly in `ocr/` is not a Rendition.
_FOLDERS = {
    Rendition.PYPDF: Path("pypdf"),
    Rendition.OCR: Path("ocr", "plain"),
    Rendition.OCR_FIGURES: Path("ocr", "figures"),
}


def _directory(root: Path, rendition: Rendition) -> Path:
    return Path(root) / _FOLDERS[rendition]


def rendition_file(root: Path, rendition: Rendition, file_stem: str) -> Path:
    """Where the Rendition of the Document whose PDF is `<file_stem>.pdf` lives under `root`."""
    return _directory(root, rendition) / f"{file_stem}.md"


def old_ocr_files(root: Path) -> list[Path]:
    """The OCR texts in the layout from before there was an `ocr_figures` Rendition, to migrate."""
    return sorted(Path(root, "ocr").glob("*.md"))


def old_ocr_copies(root: Path) -> Path:
    """Where the migration keeps the files it split."""
    return Path(root, "ocr", "before-migration")


def fingerprint(path: Path) -> str:
    """Content hash of a Markdown Rendition; Chunks cut from another version are Stale."""
    return bytes_fingerprint(Path(path).read_bytes())


def bytes_fingerprint(content: bytes) -> str:
    """The `fingerprint` of a file with this content."""
    return hashlib.sha256(content).hexdigest()


class Page(BaseModel):
    number: int = Field(description="1-based page number in the source PDF.")
    text: str


class SourceText(BaseModel):
    """Which text of a Markdown Rendition something was made from."""

    text_hash: str | None = Field(
        default=None,
        description="Hash of the text without its frontmatter; None for a text without text_version.",
    )
    figure_values: bool = Field(
        default=False, description="The text holds values read from figures."
    )


class FiguresRead(BaseModel):
    """How far the figures of an `ocr_figures` Rendition have been read."""

    read: int
    values: int
    failed: list[str] = Field(
        default_factory=list, description="Figures to try again, as `<page>:<box>`."
    )


class RenditionDocument(BaseModel):
    doi: str
    rendition: Rendition
    path: str
    pages: list[Page]
    back_matter_from: int | None = Field(
        default=None,
        description="Page where References/Acknowledgements start; text from there on is cut.",
    )
    pdf_title: str | None = Field(
        default=None, description="The title in the PDF's metadata, often missing or not a title."
    )
    source_text: SourceText = Field(
        default_factory=SourceText, description="The whole text, back matter included."
    )


def _split_frontmatter(markdown: str) -> tuple[str, str]:
    """The frontmatter ("" without one) and the body."""
    if markdown.startswith("---"):
        end = markdown.find("\n---", 3)
        if end != -1:
            return markdown[3:end], markdown[end + 4 :]
    return "", markdown


def _read_frontmatter(path: Path) -> str:
    """The frontmatter of the file, read without the rest of it."""
    lines: list[str] = []
    with path.open(encoding="utf-8") as file:
        if file.readline().rstrip() != "---":
            return ""
        for line in file:
            if line.rstrip() == "---":
                return "".join(lines)
            lines.append(line)
    return ""  # never closed


def with_frontmatter(markdown: str, **values: Any) -> str:
    """The Rendition with these frontmatter keys set at its end; None removes a key."""
    frontmatter, body = _split_frontmatter(markdown)
    lines = [
        line
        for line in frontmatter.strip("\n").split("\n")
        if line and line.partition(":")[0] not in values
    ]
    lines += [f"{key}: {json.dumps(value)}" for key, value in values.items() if value is not None]
    return "\n".join(["---", *lines, "---"]) + (body if frontmatter else f"\n{body}")


def figures_read(markdown: str) -> FiguresRead | None:
    """None when the figures were not read."""
    frontmatter, _ = _split_frontmatter(markdown)
    read = _FIGURES_READ_KEY.search(frontmatter)
    if not read:
        return None
    values = _FIGURE_VALUES_KEY.search(frontmatter)
    failed = _FIGURES_FAILED_KEY.search(frontmatter)
    return FiguresRead(
        read=int(read.group(1)),
        values=int(values.group(1)) if values else 0,
        failed=json.loads(failed.group(1)) if failed else [],
    )


def body_hash(markdown: str) -> str:
    """Hash of the text without its frontmatter, whether or not it has a text_version. Line ends don't
    count: some readers of a Rendition keep CRLF, others don't."""
    _, body = _split_frontmatter(markdown.replace("\r\n", "\n"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def ocr_text_hash(markdown: str) -> str | None:
    """The body hash of the `ocr` text this `ocr_figures` text was made from, if it says so."""
    frontmatter, _ = _split_frontmatter(markdown)
    made_from = _OCR_TEXT_KEY.search(frontmatter)
    return json.loads(made_from.group(1)) if made_from else None


def source_text(markdown: str) -> SourceText:
    frontmatter, _ = _split_frontmatter(markdown)
    figure_values = _FIGURE_VALUES_KEY.search(frontmatter)
    return SourceText(
        text_hash=body_hash(markdown) if _TEXT_VERSION_KEY.search(frontmatter) else None,
        figure_values=figure_values is not None and int(figure_values.group(1)) > 0,
    )


def _pdf_title(markdown: str) -> str | None:
    frontmatter, _ = _split_frontmatter(markdown)
    title = _TITLE_KEY.search(frontmatter)
    return json.loads(title.group(1)) if title else None


def page_starts(markdown: str) -> list[tuple[int, int]]:
    """Where each page's heading starts, and its number."""
    return [(match.start(), int(match.group(1))) for match in _PAGE_HEADING.finditer(markdown)]


def split_pages(markdown: str) -> list[Page]:
    _, body = _split_frontmatter(markdown)
    matches = list(_PAGE_HEADING.finditer(body))
    pages: list[Page] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        pages.append(Page(number=int(match.group(1)), text=body[match.end() : end].strip()))
    return pages


def cut_back_matter(pages: list[Page]) -> tuple[list[Page], int | None]:
    """Drop everything from the References/Acknowledgements heading on.

    Only a heading in the second half of the document counts, so a stray
    "References" line near the start can't cut away the paper.
    """
    first_eligible = len(pages) // 2
    for index in range(first_eligible, len(pages)):
        match = _BACK_MATTER_HEADING.search(pages[index].text)
        if match:
            kept = pages[:index]
            head = pages[index].text[: match.start()].strip()
            if head:
                kept.append(Page(number=pages[index].number, text=head))
            return kept, pages[index].number
    return pages, None


class RenditionStore(BaseModel):
    root: Path
    doi_overrides: dict[str, str] = Field(default_factory=dict)

    def directory(self, rendition: Rendition) -> Path:
        return _directory(self.root, rendition)

    def available(self, rendition: Rendition) -> dict[str, Path]:
        """DOI -> Markdown path for every Document that has this Rendition."""
        directory = self.directory(rendition)
        if not directory.is_dir():
            return {}
        found: dict[str, Path] = {}
        for path in sorted(directory.glob("*.md")):
            try:
                found[doi_from_file_stem(path.stem, self.doi_overrides)] = path
            except ValueError:
                continue  # not a corpus file, e.g. notes
        return found

    def possibly_incomplete(self) -> dict[str, bool]:
        """DOI -> whether the Document's PDF has only one page, so may be just a preview.

        Read from the Renditions, as opening every PDF is slow; a Document of which none says how
        many pages there are is left out. When they disagree, one is left from a PDF since
        replaced, and the highest number counts.
        """
        page_counts: dict[str, int] = {}
        for rendition in Rendition:
            for doi, path in self.available(rendition).items():
                match = _PAGE_COUNT_KEY.search(_read_frontmatter(path))
                if match:
                    page_counts[doi] = max(int(match.group(1)), page_counts.get(doi, 0))
        return {doi: count == 1 for doi, count in page_counts.items()}

    def read(self, doi: str, rendition: Rendition, cut_back: bool = True) -> RenditionDocument:
        doi = normalize_doi(doi)
        path = self.available(rendition).get(doi)
        if path is None:
            raise FileNotFoundError(
                f"no {rendition.value} Rendition for {doi} in {self.directory(rendition)}"
            )
        markdown = path.read_text(encoding="utf-8")
        pages = split_pages(markdown)
        back_matter_from = None
        if cut_back:
            pages, back_matter_from = cut_back_matter(pages)
        return RenditionDocument(
            doi=doi,
            rendition=rendition,
            path=str(path),
            pages=[page for page in pages if page.text],
            back_matter_from=back_matter_from,
            pdf_title=_pdf_title(markdown),
            source_text=source_text(markdown),
        )
