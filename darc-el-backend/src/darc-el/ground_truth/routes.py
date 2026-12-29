"""HTTP routes of Ground Truth: what is stored, importing and downloading a file, and deleting one
or all."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import Response
from infra.doi import normalize_doi
from infra.errors import NotFound
from starlette.concurrency import run_in_threadpool

from .file_reader import MAX_UPLOAD_BYTES, read_ground_truth_file
from .file_writer import write_csv, write_xlsx
from .store import ImportResult, StoredGroundTruth

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

router = APIRouter()

_CSV = "text/csv; charset=utf-8"
_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_DOWNLOADS = {"csv": (write_csv, _CSV), "xlsx": (write_xlsx, _XLSX)}

_NEO4J_ERRORS: dict[int | str, dict[str, Any]] = {
    502: {"description": "Neo4j failed or is not configured."},
    503: {"description": "Neo4j cannot be reached."},
}


def _workspace(request: Request) -> AbstractContextManager[Any]:
    """A fresh Workspace for this request; whoever takes it closes it."""
    return request.app.state.workspace()


def _summary(stored: StoredGroundTruth) -> dict[str, Any]:
    return {
        "doi": stored.doi,
        "material_count": len(stored.ground_truth.materials),
        "covered_properties": sorted(p.value for p in stored.ground_truth.covered_properties),
        "source_file": stored.source_file,
        "imported_at": stored.imported_at,
    }


@router.get(
    "/ground-truth",
    summary="List the Ground Truth",
    description=(
        "How many Documents and materials the Ground Truth holds, and per Document, by DOI: its "
        "number of materials, the Properties that were assessed (`covered_properties`), and the "
        "name and date of the import it came from. A Document may have Ground Truth without a PDF."
    ),
    response_description="The totals and the Documents; an empty list when nothing is stored.",
    responses=_NEO4J_ERRORS,
)
def list_ground_truth(request: Request) -> dict[str, Any]:
    with _workspace(request) as workspace:
        documents = [_summary(stored) for stored in workspace.ground_truth_store().read_all()]
    return {
        "document_count": len(documents),
        "material_count": sum(document["material_count"] for document in documents),
        "documents": documents,
    }


@router.post(
    "/ground-truth/import",
    summary="Import a Ground Truth file",
    description=(
        "Adds the Documents of an .xlsx or .csv file (at most 10 MB) to the Ground Truth, all or "
        "nothing. A Document stored with the same content is skipped. One stored with other "
        "content is a conflict: it stays as it is and is named in `conflicts` with the file and "
        "date it came from, unless `replace` is true. Documents that the file does not hold stay. "
        "The file is read in full first, so an unreadable one changes nothing. Work already going "
        "on keeps the Ground Truth it loaded."
    ),
    response_description=(
        "The DOIs added, skipped and replaced, the conflicts, the rows above the first DOI, which "
        "are left out (`orphan_rows`), and how many cells are not a number."
    ),
    responses={
        400: {"description": "Not .xlsx or .csv, too large, or not a readable Ground Truth."},
        **_NEO4J_ERRORS,
    },
)
async def import_ground_truth(
    request: Request,
    file: Annotated[UploadFile, File(description="The Ground Truth file (.xlsx or .csv).")],
    replace: Annotated[
        bool, Form(description="Overwrite Documents stored with other content.")
    ] = False,
) -> dict[str, Any]:
    data = await file.read(MAX_UPLOAD_BYTES + 1)

    def run() -> ImportResult:
        content = read_ground_truth_file(file.filename or "upload", data)
        with _workspace(request) as workspace:
            return workspace.ground_truth_store().import_file(content, replace=replace)

    return (await run_in_threadpool(run)).model_dump(mode="json")


@router.get(
    "/ground-truth/file",
    summary="Download the Ground Truth",
    description=(
        "The whole Ground Truth as a file in the import format, with `format` `csv` or `xlsx`: a "
        "backup, a file to edit and import again, or one to import on another install. It holds "
        "only what is stored, so columns that an import ignores, such as Tafel slope and Comment, "
        "are not in it. The same Ground Truth always gives the same CSV."
    ),
    response_class=Response,
    responses={
        200: {"content": {"text/csv": {}, _XLSX: {}}},
        400: {"description": "Unknown format."},
        404: {"description": "There is no Ground Truth."},
        413: {"description": "A text does not fit in an .xlsx cell; the CSV has no such limit."},
        **_NEO4J_ERRORS,
    },
)
def download_ground_truth(request: Request, format: str) -> Response:
    if format not in _DOWNLOADS:
        raise ValueError("format must be csv or xlsx")
    write, media_type = _DOWNLOADS[format]
    with _workspace(request) as workspace:
        documents = {
            stored.doi: stored.ground_truth for stored in workspace.ground_truth_store().read_all()
        }
    if not documents:
        raise NotFound("There is no Ground Truth to download")
    return Response(
        content=write(documents),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="ground_truth.{format}"'},
    )


# After /ground-truth/file, which this path would catch too.
@router.get(
    "/ground-truth/{doi:path}",
    summary="Read one Document's Ground Truth",
    description=(
        "What `GET /ground-truth` lists for the Document, and its material rows as stored, in "
        "stored order. An entry that is not a number is under `unparsed` with its original text. "
        "Only for the `covered_properties` does a missing value mean that the Document does not "
        "report it."
    ),
    response_description="The Document's entry in the list, with its `materials`.",
    responses={
        400: {"description": "Not a DOI."},
        404: {"description": "The Document has no Ground Truth."},
        **_NEO4J_ERRORS,
    },
)
def read_document_ground_truth(request: Request, doi: str) -> dict[str, Any]:
    doi = normalize_doi(doi)
    with _workspace(request) as workspace:
        documents = {stored.doi: stored for stored in workspace.ground_truth_store().read_all()}
    stored = documents.get(doi)
    if stored is None:
        raise NotFound(f"No Ground Truth for {doi}")
    materials = [row.model_dump(mode="json") for row in stored.ground_truth.materials]
    return {**_summary(stored), "materials": materials}


@router.delete(
    "/ground-truth",
    summary="Delete the whole Ground Truth",
    description=(
        "Benchmarks are then unavailable and runs without a scope cover the whole Corpus. PDFs, "
        "Markdown Renditions and Property Findings are kept."
    ),
    response_description="How many Documents had Ground Truth.",
    responses={404: {"description": "There is no Ground Truth."}, **_NEO4J_ERRORS},
)
def delete_ground_truth(request: Request) -> dict[str, Any]:
    with _workspace(request) as workspace:
        return {"removed": workspace.ground_truth_store().delete_all()}


@router.delete(
    "/ground-truth/{doi:path}",
    summary="Delete one Document's Ground Truth",
    description="The Document itself and its Property Findings are kept.",
    response_description="The DOI whose Ground Truth was deleted.",
    responses={
        400: {"description": "Not a DOI."},
        404: {"description": "The Document has no Ground Truth."},
        **_NEO4J_ERRORS,
    },
)
def delete_document_ground_truth(request: Request, doi: str) -> dict[str, Any]:
    doi = normalize_doi(doi)
    with _workspace(request) as workspace:
        workspace.ground_truth_store().delete(doi)
    return {"doi": doi}
