"""Where the Ground Truth is kept, and what importing a file into it does."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Mapping
from typing import Protocol

from infra.clock import utc_now
from infra.doi import normalize_doi
from infra.errors import NotFound
from pydantic import BaseModel, Field

from .models import DocumentGroundTruth
from .workbook import GroundTruthFileContent


class StoredGroundTruth(BaseModel):
    """The Ground Truth of one Document as stored, and where it came from."""

    doi: str
    ground_truth: DocumentGroundTruth
    source_file: str = Field(description="Name of the file it was imported from.")
    imported_at: str = Field(description="When it was imported (ISO time, UTC).")


class ImportConflict(BaseModel):
    """A Document that the file gives other values than stored; the stored ones were kept."""

    doi: str
    source_file: str = Field(description="The file the stored values came from.")
    imported_at: str = Field(description="When the stored values were imported.")


class ImportResult(BaseModel):
    """What a Ground Truth Import did, by DOI in the order of the file."""

    added: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list, description="Stored with the same content.")
    replaced: list[str] = Field(default_factory=list)
    conflicts: list[ImportConflict] = Field(default_factory=list)
    orphan_rows: list[int] = Field(
        default_factory=list, description="Rows of the file above its first DOI: left out."
    )
    unparsed_cell_count: int = Field(
        default=0, description="Cells of the file that are neither blank nor a number."
    )


def _rows(document: DocumentGroundTruth) -> Counter[tuple[Hashable, ...]]:
    """How often each material row occurs, whatever the order."""
    return Counter(
        (
            row.material,
            frozenset(row.values.items()),
            frozenset(row.unparsed.items()),
            row.economic_viability,
        )
        for row in document.materials
    )


def _same(one: DocumentGroundTruth, other: DocumentGroundTruth) -> bool:
    return one.covered_properties == other.covered_properties and _rows(one) == _rows(other)


def plan_import(
    stored: Mapping[str, StoredGroundTruth],
    content: GroundTruthFileContent,
    *,
    replace: bool = False,
) -> ImportResult:
    """What importing the file into the stored Documents (by DOI) does. A new Document is added,
    one stored with the same content is skipped, and one stored with other content is a conflict
    that keeps what is stored, or is replaced with `replace`. Two versions are the same when they
    cover the same Properties and hold the same material rows, each as often, in any order."""
    result = ImportResult(
        orphan_rows=content.orphan_rows, unparsed_cell_count=content.unparsed_cell_count
    )
    for doi, document in content.ground_truth.documents.items():
        found = stored.get(doi)
        if found is None:
            result.added.append(doi)
        elif _same(found.ground_truth, document):
            result.skipped.append(doi)
        elif replace:
            result.replaced.append(doi)
        else:
            result.conflicts.append(
                ImportConflict(
                    doi=doi, source_file=found.source_file, imported_at=found.imported_at
                )
            )
    return result


def documents_to_store(
    result: ImportResult, content: GroundTruthFileContent, imported_at: str
) -> list[StoredGroundTruth]:
    """The Documents of the file that the planned import writes."""
    truth = content.ground_truth
    return [
        StoredGroundTruth(
            doi=doi,
            ground_truth=truth.documents[doi],
            source_file=truth.source,
            imported_at=imported_at,
        )
        for doi in result.added + result.replaced
    ]


class GroundTruthStore(Protocol):
    """The one common Ground Truth. Every import and delete is all or nothing."""

    def read_all(self) -> list[StoredGroundTruth]:
        """Every Document's Ground Truth, by DOI; empty when nothing is stored. A store that
        cannot be read raises, so an empty list always means that there is no Ground Truth."""
        ...

    def import_file(
        self, content: GroundTruthFileContent, *, replace: bool = False
    ) -> ImportResult:
        """Import what `read_ground_truth_file` read; see plan_import for the rules."""
        ...

    def delete(self, doi: str) -> None:
        """Delete one Document's Ground Truth; NotFound when it has none."""
        ...

    def delete_all(self) -> int:
        """Delete everything and return the number of Documents; NotFound when there is none."""
        ...


class InMemoryGroundTruthStore:
    """Keeps everything in memory, for tests."""

    def __init__(self, now: Callable[[], str] = utc_now) -> None:
        self._now = now
        self._documents: dict[str, StoredGroundTruth] = {}

    def read_all(self) -> list[StoredGroundTruth]:
        return [self._documents[doi] for doi in sorted(self._documents)]

    def import_file(
        self, content: GroundTruthFileContent, *, replace: bool = False
    ) -> ImportResult:
        imported_at = self._now()
        result = plan_import(self._documents, content, replace=replace)
        for stored in documents_to_store(result, content, imported_at):
            self._documents[stored.doi] = stored
        return result

    def delete(self, doi: str) -> None:
        doi = normalize_doi(doi)
        if self._documents.pop(doi, None) is None:
            raise NotFound(f"No Ground Truth for {doi}")

    def delete_all(self) -> int:
        if not self._documents:
            raise NotFound("There is no Ground Truth to delete")
        deleted = len(self._documents)
        self._documents.clear()
        return deleted
