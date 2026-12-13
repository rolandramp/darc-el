"""The corpus: which Documents exist, and how far each one has got.

A Document exists when its PDF is in the source folder, named after its DOI
(docs/adr/0002). Its Markdown Renditions are the files Text Extraction wrote under
the extracted folder; the last Text Extraction Outcomes come from Text Extraction.
Indexing outcomes come from the chunk store.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from infra.doi import doi_from_file_stem, normalize_doi
from pydantic import BaseModel, Field
from service.chunk_store import IndexRecord
from service.rendition_store import RenditionStore, fingerprint
from vocabulary import Rendition

if TYPE_CHECKING:
    from text_extraction import FileOutcome

EXTRACTION_SOURCE_ROOT_ENV = "EXTRACTION_SOURCE_ROOT"
EXTRACTION_OUTPUT_ROOT_ENV = "EXTRACTION_OUTPUT_ROOT"

ExtractionState = Literal["exists", "missing", "failed"]
IndexingState = Literal["indexed", "not_indexed", "failed", "stale", "unknown"]

# Characters that are not allowed in a file name on any platform the corpus lives on.
_UNSAFE_FILE_CHARACTERS = re.compile(r'[<>:"\\|?*\x00-\x1f]')


def folder_inside(root: Path, relative: str, label: str, root_env: str) -> Path:
    """Resolve a client-supplied folder inside a server-configured root, or reject it."""
    candidate = (root / relative.strip()).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"{label} must stay inside the configured root ({root_env})")
    return candidate


class ExtractionOutcomes(Protocol):
    """The Text Extraction Outcomes the Corpus reads and forgets; Text Extraction keeps them."""

    def last(self) -> Mapping[tuple[str, str], FileOutcome]:
        """(PDF file name, Rendition value) -> the last outcome."""
        ...

    def forget(self, source: str) -> None:
        """Forget every outcome for the PDF named `source`."""
        ...


class UploadRejected(ValueError):
    """An uploaded file can't become a Document; the message says why."""


class DuplicateDocument(UploadRejected):
    pass


class ExtractionStatus(BaseModel):
    state: ExtractionState
    written_at: str | None = Field(default=None, description="When the Markdown file was written.")
    error: str | None = Field(
        default=None,
        description="Error of the last attempt, when it failed (also set when an older file survived).",
    )


class IndexingStatus(BaseModel):
    state: IndexingState
    chunk_count: int = 0
    indexed_at: str | None = None
    error: str | None = None


class RenditionStatus(BaseModel):
    extraction: ExtractionStatus
    indexing: IndexingStatus


class CorpusDocument(BaseModel):
    doi: str
    file_name: str
    size_bytes: int
    added_at: str
    in_ground_truth: bool
    renditions: dict[str, RenditionStatus]


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def file_stem_for_doi(doi: str) -> str:
    """The PDF file stem of a Document: its DOI with '/' replaced by '_'."""
    return doi.replace("/", "_")


def extraction_status(markdown: Path | None, last_outcome: FileOutcome | None) -> ExtractionStatus:
    failed = last_outcome is not None and last_outcome.status == "failed"
    if markdown is not None and markdown.is_file():
        return ExtractionStatus(
            state="exists",
            written_at=_iso(markdown.stat().st_mtime),
            error=last_outcome.error if failed else None,
        )
    if failed:
        return ExtractionStatus(state="failed", error=last_outcome.error)
    return ExtractionStatus(state="missing")


def indexing_status(markdown: Path | None, record: IndexRecord | None) -> IndexingStatus:
    if record is None:
        return IndexingStatus(state="not_indexed")
    base = {
        "chunk_count": record.chunk_count,
        "indexed_at": record.indexed_at,
        "error": record.error,
    }
    if record.status == "failed":
        return IndexingStatus(state="failed", **base)
    if not record.chunk_count:
        return IndexingStatus(state="not_indexed", **base)
    if markdown is None or not markdown.is_file():
        return IndexingStatus(state="stale", **base)  # its Rendition is gone
    if record.source_hash and record.source_hash != fingerprint(markdown):
        return IndexingStatus(state="stale", **base)
    return IndexingStatus(state="indexed", **base)


class CorpusService:
    def __init__(
        self,
        source_root: Path,
        extracted_root: Path,
        doi_overrides: Mapping[str, str] | None = None,
        ground_truth_dois: Iterable[str] | None = None,
        outcomes: ExtractionOutcomes | None = None,
    ) -> None:
        self.source_root = source_root
        self.extracted_root = extracted_root
        self.doi_overrides = dict(doi_overrides or {})
        self.ground_truth_dois = set(ground_truth_dois or [])
        self.renditions = RenditionStore(root=extracted_root, doi_overrides=self.doi_overrides)
        self._outcomes = outcomes

    @property
    def outcomes(self) -> ExtractionOutcomes:
        if self._outcomes is None:
            # Until the Corpus slice (ticket 05) always gets them from the Workspace.
            from text_extraction import TextExtractionOutcomes

            self._outcomes = TextExtractionOutcomes(self.extracted_root)
        return self._outcomes

    # -- reading --------------------------------------------------------

    def pdfs(self) -> dict[str, Path]:
        """DOI -> PDF for every Document in the source folder."""
        if not self.source_root.is_dir():
            return {}
        found: dict[str, Path] = {}
        for path in sorted(self.source_root.iterdir(), key=lambda p: p.name.lower()):
            if not path.is_file() or path.suffix.lower() != ".pdf":
                continue
            try:
                found[doi_from_file_stem(path.stem, self.doi_overrides)] = path
            except ValueError:
                continue  # not named after a DOI: not a Document
        return found

    def rendition_path(self, doi: str, rendition: Rendition) -> Path | None:
        return self.renditions.available(rendition).get(normalize_doi(doi))

    def list_documents(
        self, index_states: Mapping[tuple[str, Rendition], IndexRecord] | None
    ) -> list[CorpusDocument]:
        """Every Document with its extraction and indexing state per Rendition.

        `index_states` None means the chunk store could not be asked: indexing is `unknown`.
        """
        last_outcomes = self.outcomes.last()
        available = {rendition: self.renditions.available(rendition) for rendition in Rendition}

        documents: list[CorpusDocument] = []
        for doi, pdf in self.pdfs().items():
            renditions: dict[str, RenditionStatus] = {}
            for rendition in Rendition:
                markdown = available[rendition].get(doi)
                if index_states is None:
                    indexing = IndexingStatus(state="unknown")
                else:
                    indexing = indexing_status(markdown, index_states.get((doi, rendition)))
                renditions[rendition.value] = RenditionStatus(
                    extraction=extraction_status(
                        markdown, last_outcomes.get((pdf.name, rendition.value))
                    ),
                    indexing=indexing,
                )
            stat = pdf.stat()
            documents.append(
                CorpusDocument(
                    doi=doi,
                    file_name=pdf.name,
                    size_bytes=stat.st_size,
                    added_at=_iso(stat.st_mtime),
                    in_ground_truth=doi in self.ground_truth_dois,
                    renditions=renditions,
                )
            )
        return documents

    # -- changing -------------------------------------------------------

    def resolve_upload_doi(self, file_name: str, doi: str | None) -> tuple[str, str]:
        """(DOI, file stem) for an upload: the DOI field wins over the file name."""
        if doi and doi.strip():
            try:
                normalized = normalize_doi(doi)
            except ValueError as exc:
                raise UploadRejected(f"{doi!r} is not a DOI") from exc
            stem = file_stem_for_doi(normalized)
        else:
            stem = Path(file_name).stem
            try:
                normalized = doi_from_file_stem(stem, self.doi_overrides)
            except ValueError as exc:
                raise UploadRejected(
                    f"{file_name}: the file name is not a DOI (like 10.1002_adfm.202107862.pdf); "
                    "give the DOI in the form"
                ) from exc
        if _UNSAFE_FILE_CHARACTERS.search(stem):
            raise UploadRejected(f"DOI {normalized} contains characters a file name can't hold")
        if stem not in self.doi_overrides:
            try:
                round_trip = doi_from_file_stem(stem)
            except ValueError:
                round_trip = None
            if round_trip != normalized:
                raise UploadRejected(
                    f"DOI {normalized} can't be recovered from a file name; "
                    "add it to config/doi_overrides.yaml first"
                )
        return normalized, stem

    def store_upload(self, file_name: str, data: bytes, doi: str | None = None) -> tuple[str, Path]:
        """Add one uploaded PDF to the corpus; return (DOI, stored path)."""
        if Path(file_name).suffix.lower() != ".pdf" or not data.startswith(b"%PDF"):
            raise UploadRejected(f"{file_name}: only PDF files can be uploaded")
        normalized, stem = self.resolve_upload_doi(file_name, doi)
        existing = self.pdfs().get(normalized)
        if existing is not None:
            raise DuplicateDocument(f"Document {normalized} already exists ({existing.name})")
        self.source_root.mkdir(parents=True, exist_ok=True)
        target = self.source_root / f"{stem}.pdf"
        # Write then rename, so a listing never sees half a PDF.
        temp = target.with_name(target.name + ".part")
        temp.write_bytes(data)
        os.replace(temp, target)
        return normalized, target

    def delete(self, doi: str) -> dict[str, Any]:
        """Remove the Document's PDF and its Markdown Renditions. Chunks are the caller's."""
        normalized = normalize_doi(doi)
        pdf = self.pdfs().get(normalized)
        if pdf is None:
            raise FileNotFoundError(f"No Document {normalized}")
        removed: list[str] = []
        for rendition in Rendition:
            markdown = self.rendition_path(normalized, rendition)
            if markdown is not None:
                markdown.unlink(missing_ok=True)
                removed.append(rendition.value)
        pdf.unlink()
        self.outcomes.forget(pdf.name)
        return {"doi": normalized, "file_name": pdf.name, "renditions_removed": removed}


__all__ = [
    "CorpusDocument",
    "CorpusService",
    "DuplicateDocument",
    "EXTRACTION_OUTPUT_ROOT_ENV",
    "EXTRACTION_SOURCE_ROOT_ENV",
    "ExtractionOutcomes",
    "UploadRejected",
    "extraction_status",
    "file_stem_for_doi",
    "folder_inside",
    "indexing_status",
]
