"""Read Markdown Renditions written by Text Extraction: <root>/<rendition>/<file stem>.md."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from core.doi import doi_from_file_stem, normalize_doi
from core.property_analysis import Rendition
from pydantic import BaseModel, Field

EXTRACTION_OUTPUT_ROOT_ENV = "EXTRACTION_OUTPUT_ROOT"
DEFAULT_EXTRACTION_OUTPUT_ROOT = "/app/extracted"

_PAGE_HEADING = re.compile(r"^## Page (\d+)\s*$", re.MULTILINE)
# A line that is only "References", "Notes and references" or "Acknowledgements",
# optionally as a Markdown heading or numbered. Both Renditions write it like this.
_BACK_MATTER_HEADING = re.compile(
    r"^[ \t]*(?:#+[ \t]*)?(?:[0-9.]+[ \t]*)?"
    r"(?:references|notes and references|references and notes|acknowledge?ments?)"
    r"[ \t]*:?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


def resolve_extraction_output_root() -> Path:
    return Path(os.getenv(EXTRACTION_OUTPUT_ROOT_ENV, "").strip() or DEFAULT_EXTRACTION_OUTPUT_ROOT)


def fingerprint(path: Path) -> str:
    """Content hash of a Markdown Rendition; Chunks cut from another version are Stale."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Page(BaseModel):
    number: int = Field(description="1-based page number in the source PDF.")
    text: str


class RenditionDocument(BaseModel):
    doi: str
    rendition: Rendition
    path: str
    pages: list[Page]
    back_matter_from: int | None = Field(
        default=None,
        description="Page where References/Acknowledgements start; text from there on is cut.",
    )


def _strip_frontmatter(markdown: str) -> str:
    if markdown.startswith("---"):
        end = markdown.find("\n---", 3)
        if end != -1:
            return markdown[end + 4 :]
    return markdown


def split_pages(markdown: str) -> list[Page]:
    body = _strip_frontmatter(markdown)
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
        return self.root / rendition.value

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

    def read(self, doi: str, rendition: Rendition, cut_back: bool = True) -> RenditionDocument:
        doi = normalize_doi(doi)
        path = self.available(rendition).get(doi)
        if path is None:
            raise FileNotFoundError(
                f"no {rendition.value} Rendition for {doi} in {self.directory(rendition)}"
            )
        pages = split_pages(path.read_text(encoding="utf-8"))
        back_matter_from = None
        if cut_back:
            pages, back_matter_from = cut_back_matter(pages)
        return RenditionDocument(
            doi=doi,
            rendition=rendition,
            path=str(path),
            pages=[page for page in pages if page.text],
            back_matter_from=back_matter_from,
        )
