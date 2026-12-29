"""The Documents: which exist, how far each one has got, adding and deleting them.

A Document exists when its PDF is in the source folder, named after its DOI.
Its Markdown Renditions are the files Text Extraction wrote under
the extracted folder. Its Text Extraction Outcomes and its Chunks are reached through the
`TextExtractionOutcomes` and `ChunkRecords` the Workspace passes in.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from infra.doi import doi_from_file_stem, normalize_doi
from infra.files import write_atomically
from pydantic import BaseModel, Field
from vocabulary import Rendition

from .records import ChunkRecords, IndexingRecord, TextExtractionOutcome, TextExtractionOutcomes
from .renditions import (
    FiguresRead,
    RenditionFile,
    RenditionStore,
    figures_read,
    ocr_text_hash,
    only_one_page,
)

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
    figures: FiguresRead | None = Field(
        default=None,
        description="ocr_figures only: the figures read into the Rendition; null when they were "
        "not read.",
    )
    from_earlier_ocr: bool | None = Field(
        default=None,
        description="ocr_figures only: made from another OCR text than the Document's `ocr` "
        "Rendition now has; null when that can't be told.",
    )


class IndexingStatus(BaseModel):
    state: IndexingState
    chunk_count: int = 0
    indexed_at: str | None = None
    error: str | None = None


class ChunkSetStatus(IndexingStatus):
    """The Indexing state of one Chunk set."""

    chunk_set: str = Field(description="The set's id.")
    chunk_version: str | None = Field(
        default=None, description="The Chunk version's name at the last Indexing."
    )
    chunk_values: dict[str, Any] | None = Field(
        default=None, description="The Chunk version's effective values."
    )
    embedding_model: str | None = None


class RenditionStatus(BaseModel):
    extraction: ExtractionStatus
    indexing: IndexingStatus = Field(
        description="Of the default Chunk version with the current embedding model."
    )
    other_chunk_sets: list[ChunkSetStatus] = Field(
        default_factory=list,
        description="The Chunks of other versions or embedding models kept beside it.",
    )


class CorpusDocument(BaseModel):
    doi: str
    file_name: str
    size_bytes: int
    added_at: str
    in_ground_truth: bool
    possibly_incomplete: bool | None = Field(
        default=None,
        description="Its PDF has only one page, so may be just a preview; null when no Rendition "
        "says how many pages there are.",
    )
    renditions: dict[str, RenditionStatus]


class DocumentList(BaseModel):
    documents: list[CorpusDocument]
    index_error: str | None = Field(
        default=None,
        description="Why the chunk store could not be reached, or which Chunk set is the default "
        "could not be told; Indexing states are then unknown.",
    )


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def file_stem_for_doi(doi: str) -> str:
    """The PDF file stem of a Document: its DOI with '/' replaced by '_'."""
    return doi.replace("/", "_")


def document_pdfs(source_root: Path, doi_overrides: Mapping[str, str]) -> dict[str, Path]:
    """DOI -> PDF for every Document whose PDF is in `source_root`."""
    if not source_root.is_dir():
        return {}
    found: dict[str, Path] = {}
    for path in sorted(source_root.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file() or path.suffix.lower() != ".pdf":
            continue
        try:
            found[doi_from_file_stem(path.stem, doi_overrides)] = path
        except ValueError:
            continue  # not named after a DOI: not a Document
    return found


def pdf_page_count(path: Path) -> int | None:
    """How many pages the PDF has; None when it can't be read."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        with path.open("rb") as file:
            return len(PdfReader(file).pages)
    except (OSError, PyPdfError):
        return None


def read_rendition(path: Path | None) -> RenditionFile | None:
    """The Rendition at `path`; None without one, or when it was deleted since it was listed."""
    if path is None:
        return None
    try:
        return RenditionFile(path)
    except FileNotFoundError:
        return None


def extraction_status(
    markdown: RenditionFile | None, last_outcome: TextExtractionOutcome | None
) -> ExtractionStatus:
    failed = last_outcome is not None and last_outcome.status == "failed"
    if markdown is not None:
        return ExtractionStatus(
            state="exists",
            written_at=_iso(markdown.modified_at),
            error=last_outcome.error if failed else None,
        )
    if failed:
        return ExtractionStatus(state="failed", error=last_outcome.error)
    return ExtractionStatus(state="missing")


def from_earlier_ocr(figures_markdown: str, ocr: RenditionFile | None) -> bool | None:
    """Whether the `ocr_figures` text was made from another text than the one now in `ocr`; None
    without that file, or when the text doesn't say what it was made from."""
    made_from = ocr_text_hash(figures_markdown)
    if made_from is None or ocr is None:
        return None
    return made_from != ocr.body_hash


def indexing_status(
    markdown: RenditionFile | None, record: IndexingRecord | None
) -> IndexingStatus:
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
    if markdown is None:
        return IndexingStatus(state="stale", **base)  # its Rendition is gone
    if record.source_hash and record.source_hash != markdown.fingerprint:
        return IndexingStatus(state="stale", **base)
    return IndexingStatus(state="indexed", **base)


def other_chunk_sets(
    markdown: RenditionFile | None, records: Mapping[str, IndexingRecord], default: str
) -> list[ChunkSetStatus]:
    """The state of every Chunk set in `records` (set id -> record) but the default one."""
    others = [
        ChunkSetStatus(
            chunk_set=chunk_set,
            chunk_version=record.chunk_version,
            chunk_values=record.chunk_values,
            embedding_model=record.embedding_model,
            **indexing_status(markdown, record).model_dump(),
        )
        for chunk_set, record in records.items()
        if chunk_set != default
    ]
    return sorted(others, key=lambda other: (other.chunk_version or "", other.chunk_set))


class CorpusService:
    def __init__(
        self,
        source_root: Path,
        extracted_root: Path,
        doi_overrides: Mapping[str, str] | None = None,
        *,
        ground_truth_dois: Callable[[], Collection[str]],
        outcomes: TextExtractionOutcomes,
        chunk_records: Callable[[], ChunkRecords],
        default_chunk_set_id: Callable[[], str],
    ) -> None:
        """`ground_truth_dois` gives the Documents with Ground Truth; only the Document list asks.
        `chunk_records` gives the chunk store when it is first needed; it may raise when the
        store can't be reached, and the Corpus then reports why instead of failing.
        `default_chunk_set_id` gives the id of the Chunk set whose state is a Rendition's Indexing
        state; it may raise too, when no embedding model or Chunk version is configured."""
        self.source_root = source_root
        self.extracted_root = extracted_root
        self.doi_overrides = dict(doi_overrides or {})
        self.renditions = RenditionStore(root=extracted_root, doi_overrides=self.doi_overrides)
        self.outcomes = outcomes
        self._ground_truth_dois = ground_truth_dois
        self._chunk_records = chunk_records
        self._default_chunk_set_id = default_chunk_set_id

    def _with_chunks(self, action: Callable[[ChunkRecords], Any]) -> tuple[Any, str | None]:
        """(result, None), or (None, why) when the chunk store can't be reached or fails."""
        try:
            return action(self._chunk_records()), None
        except Exception as exc:
            return None, str(exc)

    # -- reading --------------------------------------------------------

    def pdfs(self) -> dict[str, Path]:
        """DOI -> PDF for every Document in the source folder."""
        return document_pdfs(self.source_root, self.doi_overrides)

    def pdf_path(self, doi: str) -> Path | None:
        return self.pdfs().get(normalize_doi(doi))

    def rendition_path(self, doi: str, rendition: Rendition) -> Path | None:
        return self.renditions.available(rendition).get(normalize_doi(doi))

    def list_documents(self) -> DocumentList:
        """Every Document with its Text Extraction and Indexing state per Rendition.

        The Indexing state is the default Chunk set's; the other sets are listed beside it.
        When the chunk store can't be reached or the default set can't be told, every Indexing
        state is `unknown` and `index_error` says why.
        """
        found, index_error = self._with_chunks(
            lambda chunks: (chunks.index_states(), self._default_chunk_set_id())
        )
        records: dict[tuple[str, Rendition], dict[str, IndexingRecord]] = {}
        if found is not None:
            index_states, default = found
            for (doi, rendition, chunk_set), record in index_states.items():
                records.setdefault((doi, rendition), {})[chunk_set] = record
        ground_truth_dois = self._ground_truth_dois()
        last_outcomes = self.outcomes.last()
        available = {rendition: self.renditions.available(rendition) for rendition in Rendition}

        documents: list[CorpusDocument] = []
        for doi, pdf in self.pdfs().items():
            renditions: dict[str, RenditionStatus] = {}
            files = {
                rendition: read_rendition(available[rendition].get(doi)) for rendition in Rendition
            }
            for rendition, markdown in files.items():
                others: list[ChunkSetStatus] = []
                if found is None:
                    indexing = IndexingStatus(state="unknown")
                else:
                    sets = records.get((doi, rendition), {})
                    indexing = indexing_status(markdown, sets.get(default))
                    others = other_chunk_sets(markdown, sets, default)
                extraction = extraction_status(
                    markdown, last_outcomes.get((pdf.name, rendition.value))
                )
                if rendition is Rendition.OCR_FIGURES and markdown is not None:
                    extraction.figures = figures_read(markdown.text)
                    extraction.from_earlier_ocr = from_earlier_ocr(
                        markdown.text, files[Rendition.OCR]
                    )
                renditions[rendition.value] = RenditionStatus(
                    extraction=extraction,
                    indexing=indexing,
                    other_chunk_sets=others,
                )
            stat = pdf.stat()
            documents.append(
                CorpusDocument(
                    doi=doi,
                    file_name=pdf.name,
                    size_bytes=stat.st_size,
                    added_at=_iso(stat.st_mtime),
                    in_ground_truth=doi in ground_truth_dois,
                    possibly_incomplete=only_one_page(
                        file.page_count for file in files.values() if file is not None
                    ),
                    renditions=renditions,
                )
            )
        return DocumentList(documents=documents, index_error=index_error)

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
        existing = self.pdf_path(normalized)
        if existing is not None:
            raise DuplicateDocument(f"Document {normalized} already exists ({existing.name})")
        target = self.source_root / f"{stem}.pdf"
        # So a listing never sees half a PDF.
        write_atomically(target, data)
        return normalized, target

    def delete(self, doi: str) -> dict[str, Any]:
        """Remove the Document's PDF, Markdown Renditions, Text Extraction Outcomes and Chunks.

        Property Findings are kept. A chunk store that can't be reached does
        not stop the rest: `chunks_removed` is then 0 and `chunk_error` says why.
        """
        normalized = normalize_doi(doi)
        pdf = self.pdf_path(normalized)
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
        chunks_removed, chunk_error = self._with_chunks(
            lambda chunks: chunks.delete_document(normalized)
        )
        return {
            "doi": normalized,
            "file_name": pdf.name,
            "renditions_removed": removed,
            "chunks_removed": chunks_removed or 0,
            "chunk_error": chunk_error,
        }


__all__ = [
    "CorpusDocument",
    "CorpusService",
    "DocumentList",
    "DuplicateDocument",
    "EXTRACTION_OUTPUT_ROOT_ENV",
    "EXTRACTION_SOURCE_ROOT_ENV",
    "ExtractionStatus",
    "IndexingStatus",
    "RenditionStatus",
    "UploadRejected",
    "document_pdfs",
    "extraction_status",
    "file_stem_for_doi",
    "folder_inside",
    "from_earlier_ocr",
    "indexing_status",
    "pdf_page_count",
    "read_rendition",
]
