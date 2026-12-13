from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from api.background_operations import (
    BackgroundOperations,
    Launch,
    Operation,
    OperationBusy,
)
from api.errors import DOMAIN_ERRORS, Unavailable, upstream
from core.doi import normalize_doi
from core.download_request import DownloadRequest
from core.errors import NotFound
from core.extraction import (
    BatchExtractionRequest,
    ExtractionMethod,
    FileOutcome,
)
from core.ocr_request import OcrMode
from core.property_analysis import (
    AnalysisRun,
    AnalysisRunRequest,
    FindingOutcome,
    Property,
    Rendition,
)
from core.version import backend_version
from fastapi import APIRouter, Body, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field
from service.analysis_store import AnalysisStore
from service.benchmark_service import (
    documents_to_csv,
    rows_to_csv,
)
from service.corpus_analysis import (
    combined_findings_csv,
    latest_corpus_run_ids,
    matrix_to_csv,
    not_covered,
    readiness,
    reporting_matrix,
)
from service.corpus_service import CorpusService, DuplicateDocument, UploadRejected
from service.document_service import DocumentService  # type: ignore[import-not-found]
from service.download_service import ZoteroDownloadService
from service.embedding_service import EmbeddingService
from service.finding_export import findings_to_csv
from service.ground_truth_service import MAX_UPLOAD_BYTES, XLSX_MEDIA_TYPE
from service.ocr_service import (
    UnsupportedOcrInputError,
    describe_ocr_unavailable,
)
from service.pipeline_service import (
    PipelineEvents,
    PipelineReport,
    PipelineRequest,
    StageReport,
    run_scope,
)
from service.prompt_set_service import (
    PromptSetFile,
    read_prompt_set_file,
    resolve_prompts_dir,
    save_prompt_set_file,
)
from service.prompt_trial_service import PromptTrialRequest
from service.rendition_index_service import IndexOutcome
from service.workspace import (
    EXTRACTION_OUTPUT_ROOT_ENV,
    EXTRACTION_SOURCE_ROOT_ENV,
    Workspace,
)
from starlette.concurrency import run_in_threadpool

router = APIRouter()


class SearchRequest(BaseModel):
    query: str = Field(description="Natural-language search text.")
    top_k: int = Field(default=5, ge=1, le=100, description="Number of chunks to return.")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set_download_status(request: Request, **updates: object | None) -> None:
    request.app.state.download_status.update(updates)


def _set_upload_status(request: Request, **updates: object | None) -> None:
    request.app.state.upload_status.update(updates)


def _workspace(request: Request) -> Workspace:
    """A fresh Workspace for this request; whoever takes it closes it."""
    return request.app.state.workspace()


def _inside(root: Path, relative: str, label: str, root_env: str) -> Path:
    """Resolve a client-supplied folder inside a server-configured root, or reject it."""
    candidate = (root / relative.strip()).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"{label} must stay inside the configured root ({root_env})")
    return candidate


@router.get(
    "/health",
    summary="Health check",
    description="Returns a lightweight service health indicator and the backend version.",
    response_description="Service health status and version.",
)
def health() -> dict[str, str]:
    return {"status": "ok", "version": backend_version()}


@router.get(
    "/status",
    summary="Get download status",
    description="Returns the latest state for the Zotero download workflow.",
    response_description="Current download status payload.",
)
def status(request: Request) -> dict[str, object | None]:
    return dict(request.app.state.download_status)


@router.post(
    "/download",
    summary="Download Zotero items",
    description=(
        "Downloads items from a Zotero library and persists the raw item data to disk. "
        "When no request body is supplied, server-side defaults or environment values are used."
    ),
    response_description="Download result including item count, items, and output file path.",
    responses={
        400: {"description": "Invalid or missing download configuration."},
        502: {"description": "Upstream Zotero download failed."},
    },
)
def download(
    request: Request,
    download_request: DownloadRequest | None = Body(
        default=None,
        description="Optional Zotero credentials and output settings.",
    ),
) -> dict[str, object]:
    download_service, output_file = ZoteroDownloadService.from_download_request(download_request)

    library_id = download_service.library_id
    library_type = download_service.library_type

    _set_download_status(
        request,
        state="running",
        updated_at=_now_iso(),
        library_id=library_id,
        library_type=library_type,
        output_file=output_file,
        item_count=None,
        message="Download in progress.",
    )

    try:
        items = download_service.download_items()
        download_service.save_items_to_file(items, output_file)
    except Exception as exc:  # pragma: no cover - exercised through API tests
        _set_download_status(
            request,
            state="failed",
            updated_at=_now_iso(),
            message=str(exc),
        )
        raise Unavailable(f"Download failed: {exc}") from exc

    item_count = len(items)
    _set_download_status(
        request,
        state="completed",
        updated_at=_now_iso(),
        item_count=item_count,
        message=f"Downloaded {item_count} item(s).",
    )

    return {
        "status": "completed",
        "item_count": item_count,
        "items": items,
        "output_file": output_file,
    }


@router.get(
    "/upload/status",
    summary="Get upload status",
    description="Returns the latest state for document upload and ingestion.",
    response_description="Current upload status payload.",
)
def upload_status(request: Request) -> dict[str, object | None]:
    return dict(request.app.state.upload_status)


@router.get(
    "/llm/status",
    summary="Get LLM provider status",
    description="Returns runtime status and configuration visibility for enabled LLM providers.",
    response_description="LLM client status payload.",
)
def llm_status(request: Request) -> dict[str, Any]:
    llm_client_service = request.app.state.llm_client_service
    return llm_client_service.status_payload()


def _with_chunk_store(workspace: Workspace, action):
    """Run `action(chunk_store)`; (result, None) or (None, error message)."""
    try:
        return action(workspace.chunk_store()), None
    except Exception as exc:
        return None, str(exc)


@router.get(
    "/documents",
    summary="List Documents",
    description=(
        "Every Document: a PDF in EXTRACTION_SOURCE_ROOT named after its DOI. Per Rendition "
        "(pypdf, ocr) it gives the Text Extraction state (exists, missing, failed) and the "
        "Indexing state (indexed, not_indexed, failed, stale; unknown when Neo4j is unavailable)."
    ),
    response_description="Documents, their count, and why indexing states are unknown (if so).",
)
def list_documents(request: Request) -> dict[str, Any]:
    with _workspace(request) as workspace:
        states, index_error = _with_chunk_store(workspace, lambda store: store.index_states())
        documents = workspace.corpus().list_documents(states)
    return {
        "documents": [document.model_dump(mode="json") for document in documents],
        "count": len(documents),
        "index_error": index_error,
    }


@router.get(
    "/documents/{doi:path}/renditions/{rendition}",
    summary="Read a Markdown Rendition",
    description="The Markdown file Text Extraction wrote for this Document and Rendition.",
    response_class=PlainTextResponse,
    responses={
        400: {"description": "Not a DOI."},
        404: {"description": "No such Document or Rendition."},
    },
)
def read_rendition(request: Request, doi: str, rendition: Rendition) -> PlainTextResponse:
    with _workspace(request) as workspace:
        path = workspace.corpus().rendition_path(doi, rendition)
    if path is None:
        raise NotFound(f"No {rendition.value} Rendition for {doi}")
    return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown")


@router.delete(
    "/documents/{doi:path}",
    summary="Delete a Document",
    description=(
        "Removes the Document's PDF, its Markdown Renditions and its Chunks. Property "
        "Findings of past Analysis Runs are kept."
    ),
    response_description="What was removed.",
    responses={
        400: {"description": "Not a DOI."},
        404: {"description": "No such Document."},
        409: {"description": "A Background Operation is running."},
    },
)
def delete_document(request: Request, doi: str) -> dict[str, Any]:
    busy = _operations(request).busy()
    if busy:
        raise OperationBusy(f"{busy} is running")
    with _workspace(request) as workspace:
        result = workspace.corpus().delete(doi)
        removed, chunk_error = _with_chunk_store(
            workspace, lambda store: store.delete_document(result["doi"])
        )
    result["chunks_removed"] = removed or 0
    result["chunk_error"] = chunk_error
    return result


@router.post(
    "/upload",
    summary="Upload PDFs as Documents",
    description=(
        "Stores each PDF in EXTRACTION_SOURCE_ROOT as `<DOI with / as _>.pdf`. The DOI comes "
        "from the `doi` field (one file only) or from the file name. Files that are not PDFs, "
        "have no DOI, or whose Document already exists are rejected. With `extract`, Text "
        "Extraction of the stored Documents starts in the background (GET /extract/status)."
    ),
    response_description="Outcome per file and whether extraction was started.",
    responses={400: {"description": "No files, or a DOI field with several files."}},
)
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(..., description="PDF files named after their DOI."),
    doi: str | None = Form(None, description="DOI of the file, when its name is not one."),
    extract: list[ExtractionMethod] | None = Form(
        None, description="Text Extraction Methods to run after storing."
    ),
) -> dict[str, Any]:
    if not files:
        raise ValueError("At least one file is required")
    if doi and doi.strip() and len(files) > 1:
        raise ValueError("A DOI can only be given for a single file")

    with _workspace(request) as workspace:
        corpus = workspace.corpus()
    _set_upload_status(
        request,
        state="running",
        updated_at=_now_iso(),
        item_count=len(files),
        message="Upload in progress.",
    )
    results: list[dict[str, Any]] = []
    stored: list[str] = []
    for upload_file in files:
        file_name = upload_file.filename or "uploaded-file"
        try:
            data = await upload_file.read()
            stored_doi, path = corpus.store_upload(file_name, data, doi)
        except UploadRejected as exc:
            results.append(
                {
                    "file_name": file_name,
                    "status": "duplicate" if isinstance(exc, DuplicateDocument) else "rejected",
                    "error": str(exc),
                }
            )
            continue
        stored.append(stored_doi)
        results.append(
            {"file_name": file_name, "status": "stored", "doi": stored_doi, "stored_as": path.name}
        )

    extraction: dict[str, Any] = {"status": "not_requested"}
    if extract and stored:
        try:
            extraction = await _start_extraction(
                request, BatchExtractionRequest(methods=extract, dois=stored)
            )
        except DOMAIN_ERRORS as exc:
            extraction = {"status": "not_started", "reason": getattr(exc, "detail", str(exc))}

    failed = len(files) - len(stored)
    if not stored:
        state, message = "failed", "No file was stored."
    elif failed:
        state, message = "partial", f"Stored {len(stored)} of {len(files)} file(s)."
    else:
        state, message = "completed", f"Stored {len(stored)} file(s)."
    _set_upload_status(
        request, state=state, updated_at=_now_iso(), item_count=len(stored), message=message
    )
    return {
        "status": state,
        "message": message,
        "file_count": len(files),
        "stored_count": len(stored),
        "failed_count": failed,
        "files": results,
        "extraction": extraction,
    }


@router.get(
    "/ground-truth",
    summary="Ground Truth status",
    description=(
        "Whether the Ground Truth workbook is there (GROUND_TRUTH_PATH), when it and the "
        "previous version were uploaded, and what it holds: papers, material rows, the "
        "Properties it has columns for, and rows or cells it cannot use. `error` says why an "
        "unreadable workbook cannot be read."
    ),
    response_description="The Ground Truth status.",
)
def ground_truth_status(request: Request) -> dict[str, Any]:
    with _workspace(request) as workspace:
        return workspace.ground_truth_file().status().model_dump(mode="json")


@router.get(
    "/ground-truth/file",
    summary="Download the Ground Truth",
    description="The workbook the backend uses as the Ground Truth, byte for byte.",
    response_class=FileResponse,
    responses={404: {"description": "There is no Ground Truth."}},
)
def download_ground_truth(request: Request) -> FileResponse:
    with _workspace(request) as workspace:
        path = workspace.ground_truth_file().path
    if not path.is_file():
        raise NotFound(f"No Ground Truth at {path}")
    return FileResponse(path, media_type=XLSX_MEDIA_TYPE, filename=path.name)


@router.put(
    "/ground-truth",
    summary="Upload or replace the Ground Truth",
    description=(
        "Stores the .xlsx workbook (at most 10 MB) as the Ground Truth, under its fixed name "
        "whatever the file is called. It is read in full first: a file that is not a readable "
        "Ground Truth is rejected and the current one stays. The version it replaces is kept "
        "as the previous one (POST /ground-truth/restore). Runs already going on keep the "
        "version they loaded."
    ),
    response_description="The Ground Truth status after the upload.",
    responses={400: {"description": "Not an .xlsx, too large, or not a readable Ground Truth."}},
)
async def upload_ground_truth(
    request: Request,
    file: UploadFile = File(..., description="The Ground Truth workbook (.xlsx)."),
) -> dict[str, Any]:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    with _workspace(request) as workspace:
        store = workspace.ground_truth_file()
    status = await run_in_threadpool(store.replace, file.filename or "upload", data)
    return status.model_dump(mode="json")


@router.post(
    "/ground-truth/restore",
    summary="Restore the previous Ground Truth",
    description=(
        "Swaps the current and the previous version, so restoring can itself be undone. "
        "Without a current version the previous one becomes current."
    ),
    response_description="The Ground Truth status after the swap.",
    responses={404: {"description": "There is no previous version."}},
)
def restore_ground_truth(request: Request) -> dict[str, Any]:
    with _workspace(request) as workspace:
        return workspace.ground_truth_file().restore().model_dump(mode="json")


@router.delete(
    "/ground-truth",
    summary="Delete the Ground Truth",
    description=(
        "Removes the Ground Truth and its previous version. Benchmarks are then unavailable "
        "and runs without DOIs cover the whole Corpus; Property Findings are kept."
    ),
    response_description="The files removed.",
    responses={404: {"description": "There is no Ground Truth."}},
)
def delete_ground_truth(request: Request) -> dict[str, Any]:
    with _workspace(request) as workspace:
        removed = workspace.ground_truth_file().delete()
    return {"removed": removed}


@router.post(
    "/search",
    summary="Semantic search over document chunks",
    description=(
        "Embeds the query with the configured embedding model and returns the most "
        "similar document chunks from the Neo4j vector index."
    ),
    response_description="Matching chunks ordered by cosine similarity.",
    responses={
        400: {"description": "The query is empty."},
        502: {"description": "The embedding server or Neo4j failed."},
    },
)
async def search_documents(request: Request, search_request: SearchRequest) -> dict[str, Any]:
    query = search_request.query.strip()
    if not query:
        raise ValueError("query must not be empty")

    with upstream("Query embedding"):
        embedding_service = EmbeddingService(
            llm_client_service=request.app.state.llm_client_service
        )
        query_embedding = await run_in_threadpool(embedding_service.embed_query, query)
    with upstream("Vector search"):
        results = await run_in_threadpool(
            DocumentService().search_chunks, query_embedding, search_request.top_k
        )

    return {
        "query": query,
        "model": embedding_service.model_name,
        "top_k": search_request.top_k,
        "results": results,
    }


@router.post(
    "/ocr",
    summary="Transcribe documents with OvisOCR3",
    description=(
        "Rasterises PDFs or accepts images, then runs each page through the OvisOCR3 "
        "llama.cpp server (compose profile 'ocr'). Output depends on the selected task mode: "
        "plain text, Markdown, structured JSON, layout JSON, or key-value JSON. "
        "This endpoint does not write to Neo4j."
    ),
    response_description="Per-file OCR results, one entry per processed page.",
    responses={
        400: {"description": "No files were supplied."},
        422: {"description": "Invalid mode, page selector, or missing KIE schema."},
    },
)
async def ocr_documents(
    request: Request,
    files: list[UploadFile] = File(..., description="PDF or image files to transcribe."),
    mode: OcrMode = Form(
        OcrMode.MARKDOWN,
        description="Task prompt to run: plain, markdown, structured, layout, kie_open, kie_schema.",
    ),
    pages: str | None = Form(
        None,
        description="Page selector for PDFs, e.g. '1-3,7'. Defaults to every page.",
    ),
    # Aliased so the public field name can be `schema_json` without shadowing
    # the deprecated BaseModel.schema_json attribute.
    response_schema: str | None = Form(
        None,
        alias="schema_json",
        description=(
            "JSON Schema document (type/properties) used by mode='kie_schema'. "
            "Required for that mode. A flat field map is not a schema."
        ),
    ),
) -> dict[str, Any]:
    if not files:
        raise ValueError("At least one file is required")

    if mode == OcrMode.KIE_SCHEMA and not (response_schema or "").strip():
        raise HTTPException(
            status_code=422,
            detail="mode 'kie_schema' requires a schema_json definition",
        )

    with _workspace(request) as workspace:
        ocr_service = workspace.models.ocr()

    results: list[dict[str, Any]] = []
    completed_count = 0
    for upload_file in files:
        file_name = upload_file.filename or "uploaded-file"
        try:
            data = await upload_file.read()
            result = await run_in_threadpool(
                ocr_service.ocr_document,
                file_name=file_name,
                content_type=upload_file.content_type,
                data=data,
                mode=mode,
                pages=pages,
                schema_json=response_schema,
            )
        except UnsupportedOcrInputError as exc:
            results.append({"file_name": file_name, "status": "error", "error": str(exc)})
        except ValueError as exc:
            results.append({"file_name": file_name, "status": "error", "error": str(exc)})
        except Exception as exc:  # pragma: no cover - depends on the OCR container
            results.append(
                {
                    "file_name": file_name,
                    "status": "error",
                    "error": f"OCR failed: {describe_ocr_unavailable(exc)}",
                }
            )
        else:
            completed_count += 1
            entry = result.model_dump(mode="json")
            entry["status"] = "completed"
            results.append(entry)

    total_count = len(files)
    failed_count = total_count - completed_count
    if completed_count == 0:
        response_status = "failed"
    elif failed_count > 0:
        response_status = "partial"
    else:
        response_status = "completed"

    return {
        "status": response_status,
        "model": ocr_service.model_name,
        "mode": mode.value,
        "file_count": total_count,
        "completed_count": completed_count,
        "failed_count": failed_count,
        "results": results,
    }


@router.post(
    "/extract/batch",
    status_code=202,
    summary="Extract PDFs to Markdown",
    description=(
        "Starts a background job that turns every PDF in `source_dir` (or only the Documents in "
        "`dois`) into Markdown, one file per PDF and method, at `<output_dir>/<method>/<stem>.md`. "
        "Paths are relative to the EXTRACTION_SOURCE_ROOT and EXTRACTION_OUTPUT_ROOT folders. "
        "Existing files are skipped unless `overwrite` is true. Outcomes are merged into "
        "`<output_dir>/_report.json`. Poll GET /extract/status for progress."
    ),
    response_description="The started job.",
    responses={
        400: {"description": "A folder escapes its root, or a DOI has no PDF."},
        404: {"description": "The source folder does not exist."},
        409: {
            "description": "Text Extraction, Indexing, a pipeline or an Analysis Run is running."
        },
    },
)
async def extract_batch(request: Request, payload: BatchExtractionRequest) -> dict[str, Any]:
    return await _start_extraction(request, payload)


async def _start_extraction(request: Request, payload: BatchExtractionRequest) -> dict[str, Any]:
    """Start Text Extraction as a Background Operation, or raise the error that stops it."""

    def setup(workspace: Workspace) -> Launch:
        source_dir = _inside(
            workspace.source_root, payload.source_dir, "source_dir", EXTRACTION_SOURCE_ROOT_ENV
        )
        output_dir = _inside(
            workspace.extracted_root, payload.output_dir, "output_dir", EXTRACTION_OUTPUT_ROOT_ENV
        )
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Source folder not found: {source_dir}")

        pdfs: list[Path] | None = None
        if payload.dois:
            corpus = CorpusService(
                source_root=source_dir,
                extracted_root=output_dir,
                doi_overrides=workspace.doi_overrides,
            )
            available = corpus.pdfs()
            wanted = list(dict.fromkeys(normalize_doi(d) for d in payload.dois))
            unknown = [doi for doi in wanted if doi not in available]
            if unknown:
                raise ValueError(f"No PDF for: {', '.join(unknown)}")
            pdfs = [available[doi] for doi in wanted]

        service = workspace.text_extraction_service(payload.methods)
        methods = [method.value for method in payload.methods]

        def work(operation: Operation) -> dict[str, Any]:
            def on_progress(outcome: FileOutcome, done: int, total: int) -> None:
                operation.progress(
                    outcome.model_dump(mode="json"),
                    done=done,
                    total=total,
                    current=f"{outcome.method.value}:{outcome.source}",
                )

            if pdfs is None:
                report = service.extract_directory(
                    source_dir, output_dir, payload.methods, payload.overwrite, on_progress
                )
            else:
                report = service.extract_files(
                    pdfs, output_dir, payload.methods, payload.overwrite, on_progress
                )
                service.write_report(output_dir, report)
            summary = report.summary()
            return {
                "summary": summary,
                "message": (
                    f"{summary['written']} written, {summary['skipped']} skipped, "
                    f"{summary['failed']} failed. Full report: {output_dir / '_report.json'}"
                ),
            }

        return Launch(
            work,
            fields={
                "source_dir": str(source_dir),
                "output_dir": str(output_dir),
                "methods": methods,
                "dois": list(payload.dois or []),
                "overwrite": payload.overwrite,
                "done": 0,
                "total": None,
                "recent": [],
                "summary": None,
            },
            message="Extraction started.",
            reply={
                "status": "started",
                "source_dir": str(source_dir),
                "output_dir": str(output_dir),
                "methods": methods,
                "dois": payload.dois,
                "overwrite": payload.overwrite,
            },
        )

    return await _launch(request, "extraction", setup)


@router.get(
    "/extract/status",
    summary="Get extraction status",
    description="Progress of the current or last PDF-to-Markdown extraction job.",
    response_description="Extraction job status.",
)
def extract_status(request: Request) -> dict[str, Any]:
    return dict(_operations(request).status("extraction"))


def _operations(request: Request) -> BackgroundOperations:
    return request.app.state.operations


async def _launch(
    request: Request, kind: str, setup: Callable[[Workspace], Launch]
) -> dict[str, Any]:
    """Start a Background Operation that works with its own Workspace."""
    return await _operations(request).launch(kind, request.app.state.workspace, setup)


@router.post(
    "/analysis/trial",
    summary="Prompt Trial",
    description=(
        "Runs one Prompt Set on one Document's Markdown Rendition and returns the Property "
        "Finding next to the Ground Truth, with the answer for every page. Nothing is stored. "
        "Use it to tailor the Prompt Sets in config/prompts/."
    ),
    response_description="Finding, expected Ground Truth values and per-page answers.",
    responses={
        400: {"description": "Invalid Prompt Set."},
        404: {"description": "No Markdown Rendition of that kind, or no Prompt Set file."},
        502: {
            "description": "The chat model could not be reached or gave no usable answer, "
            "or the retrieval method is not configured."
        },
    },
)
async def prompt_trial(request: Request, payload: PromptTrialRequest) -> dict[str, Any]:
    with _workspace(request) as workspace, upstream("Prompt Trial", invalid_request=True):
        service = workspace.prompt_trial_service()
        result = await run_in_threadpool(service.run, payload)
    return result.model_dump(mode="json")


class PromptSetSave(BaseModel):
    text: str = Field(description="The whole YAML file, comments included, as it is to be stored.")
    base_revision: str = Field(
        description="The revision the editor loaded; the save is refused if the file changed since."
    )


def _prompt_set_summary(file: PromptSetFile) -> dict[str, Any]:
    prompt_set = file.prompt_set
    return {
        "property": file.property.value,
        "revision": file.revision,
        "version": prompt_set.version if prompt_set else None,
        "version_tag": file.version_tag,
        "examples": len(prompt_set.examples) if prompt_set else None,
        "retrieval_queries": len(prompt_set.retrieval_queries) if prompt_set else None,
        "error": file.error,
    }


def _prompt_set_detail(file: PromptSetFile) -> dict[str, Any]:
    return {
        "property": file.property.value,
        "revision": file.revision,
        "version_tag": file.version_tag,
        "error": file.error,
        "text": file.text,
        "prompt_set": file.prompt_set.model_dump(mode="json") if file.prompt_set else None,
    }


def _read_prompt_set(prop: Property) -> PromptSetFile:
    try:
        return read_prompt_set_file(resolve_prompts_dir(), prop)
    except FileNotFoundError as exc:
        raise NotFound(f"no Prompt Set for {prop.value}") from exc


@router.get(
    "/prompt-sets",
    summary="List Prompt Sets",
    description="The Prompt Set of every Property, with its version tag; an invalid file carries its error.",
)
def list_prompt_sets() -> dict[str, Any]:
    prompt_sets = []
    for prop in Property:
        try:
            prompt_sets.append(
                _prompt_set_summary(read_prompt_set_file(resolve_prompts_dir(), prop))
            )
        except FileNotFoundError:
            prompt_sets.append({"property": prop.value, "error": "file not found"})
    return {"prompt_sets": prompt_sets}


@router.get(
    "/prompt-sets/{prop}",
    summary="Read a Prompt Set",
    description="The YAML text of one Prompt Set, its revision for saving, and its parsed content.",
    responses={404: {"description": "No Prompt Set file for the Property."}},
)
def get_prompt_set(prop: Property) -> dict[str, Any]:
    return _prompt_set_detail(_read_prompt_set(prop))


@router.put(
    "/prompt-sets/{prop}",
    summary="Save a Prompt Set",
    description=(
        "Replaces the Prompt Set file in config/prompts/ with the given YAML text, kept as "
        "written. Refused when the text is not a valid Prompt Set for the Property, or when "
        "the file changed since `base_revision`. Raise `version` by hand when the meaning "
        "of the prompt changes; the fingerprint follows every edit."
    ),
    responses={
        400: {"description": "The text is not a valid Prompt Set for this Property."},
        404: {"description": "No Prompt Set file for the Property."},
        409: {"description": "The file changed since it was loaded."},
        503: {"description": "The prompts folder is not writable."},
    },
)
def save_prompt_set(prop: Property, payload: PromptSetSave) -> dict[str, Any]:
    try:
        previous, saved = save_prompt_set_file(
            resolve_prompts_dir(), prop, payload.text, payload.base_revision
        )
    except FileNotFoundError as exc:
        raise NotFound(f"no Prompt Set for {prop.value}") from exc
    except OSError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"cannot write the Prompt Set (is config/prompts mounted read-only?): {exc}",
        ) from exc
    return _prompt_set_detail(saved) | {"previous_version_tag": previous.version_tag}


def _run_payload(run: AnalysisRun, with_outcomes: bool = True) -> dict[str, Any]:
    payload = run.model_dump(mode="json", exclude=None if with_outcomes else {"outcomes"})
    payload["summary"] = run.summary()
    return payload


@router.post(
    "/analysis/runs",
    summary="Start an Analysis Run",
    description=(
        "Runs one Analysis Method over Documents x Properties in the background and stores the "
        "Property Findings in Neo4j. Findings already stored for the same Document, Property, "
        "method, Rendition, model and Prompt Set version are reused unless `overwrite` is true. "
        "Poll GET /analysis/status for progress."
    ),
    response_description="The planned run.",
    responses={
        400: {"description": "No Documents, or invalid Prompt Set."},
        404: {"description": "A Prompt Set file is missing."},
        409: {"description": "An Analysis Run or another job is running."},
        502: {
            "description": "Neo4j or the chat model could not be set up, or the retrieval "
            "method is not configured."
        },
    },
)
async def start_analysis_run(request: Request, payload: AnalysisRunRequest) -> dict[str, Any]:
    def setup(workspace: Workspace) -> Launch:
        with upstream("Analysis Run setup", invalid_request=True):
            service = workspace.analysis_run_service()
            run, prompt_sets, asker = service.plan(payload)

        def work(operation: Operation) -> dict[str, Any]:
            def on_progress(current: AnalysisRun, outcome: FindingOutcome) -> None:
                operation.progress(
                    outcome.model_dump(mode="json"),
                    done=len(current.outcomes),
                    total=current.total,
                    current=f"{outcome.doi}:{outcome.property.value}",
                )

            finished = service.execute(
                run, prompt_sets, asker, payload.overwrite, on_progress, operation.cancelled
            )
            return {
                "state": finished.state,
                "summary": finished.summary(),
                "message": finished.message,
            }

        return Launch(
            work,
            fields={
                "run_id": run.id,
                "started_at": run.started_at,
                "method": run.method.value,
                "rendition": run.rendition.value,
                "model": run.model,
                "done": 0,
                "total": run.total,
                "recent": [],
                "summary": None,
            },
            message="Analysis Run started.",
            reply={"status": "started", "run": _run_payload(run)},
        )

    return await _launch(request, "analysis", setup)


@router.get(
    "/analysis/status",
    summary="Get Analysis Run status",
    description="Progress of the current or last Analysis Run.",
)
def analysis_status(request: Request) -> dict[str, Any]:
    return dict(_operations(request).status("analysis"))


@router.post(
    "/analysis/runs/cancel",
    summary="Cancel the running Analysis Run",
    description="Stops the run after the Finding it is working on; stored Findings are kept.",
    responses={409: {"description": "No Analysis Run is running."}},
)
def cancel_analysis_run(request: Request) -> dict[str, Any]:
    _operations(request).cancel("analysis")
    return {"status": "cancelling", "run_id": _operations(request).status("analysis").get("run_id")}


def _require_run(store: AnalysisStore, run_id: str) -> AnalysisRun:
    run = store.get_run(run_id)
    if run is None:
        raise NotFound(f"No Analysis Run with id {run_id}")
    return run


def _run_with_findings(store: AnalysisStore, run_id: str) -> tuple[AnalysisRun, list[Any]]:
    return _require_run(store, run_id), store.run_findings(run_id)


@router.get("/analysis/runs", summary="List Analysis Runs", description="Newest first.")
def list_analysis_runs(request: Request) -> dict[str, Any]:
    with _workspace(request) as workspace, upstream("Analysis store"):
        runs = workspace.analysis_store().list_runs()
    return {"runs": [_run_payload(run, with_outcomes=False) for run in runs], "count": len(runs)}


@router.get(
    "/analysis/runs/{run_id}",
    summary="Get an Analysis Run",
    description="The run with the outcome of every Document x Property.",
    responses={404: {"description": "Unknown run."}},
)
def get_analysis_run(request: Request, run_id: str) -> dict[str, Any]:
    with _workspace(request) as workspace, upstream("Analysis store"):
        return _run_payload(_require_run(workspace.analysis_store(), run_id))


@router.get(
    "/analysis/runs/{run_id}/findings",
    summary="Get a run's Property Findings",
    responses={404: {"description": "Unknown run."}},
)
def get_analysis_run_findings(request: Request, run_id: str) -> dict[str, Any]:
    with _workspace(request) as workspace, upstream("Analysis store"):
        run, findings = _run_with_findings(workspace.analysis_store(), run_id)
    return {
        "run": _run_payload(run, with_outcomes=False),
        "findings": [finding.model_dump(mode="json") for finding in findings],
        "count": len(findings),
    }


@router.get(
    "/analysis/runs/{run_id}/findings.csv",
    summary="Download a run's Property Findings as CSV",
    description="One row per value (or per statement, or per Finding without either).",
    response_class=Response,
    responses={404: {"description": "Unknown run."}},
)
def get_analysis_run_findings_csv(request: Request, run_id: str) -> Response:
    with _workspace(request) as workspace, upstream("Analysis store"):
        run, findings = _run_with_findings(workspace.analysis_store(), run_id)
    return Response(
        content=findings_to_csv(run, findings),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="findings_{run_id}.csv"'},
    )


class RenditionIndexRequest(BaseModel):
    rendition: Rendition = Rendition.OCR
    dois: list[str] | None = Field(
        default=None, description="Documents to index; empty = every Document with this Rendition."
    )
    overwrite: bool = Field(default=False, description="Re-cut and re-embed indexed Documents.")


@router.post(
    "/renditions/index",
    status_code=202,
    summary="Index Markdown Renditions for the Retrieval Method",
    description=(
        "Starts a background job that cuts each Document's Markdown Rendition into page-bound "
        "Chunks (back matter removed), embeds them and stores them in Neo4j, replacing that "
        "Rendition's earlier Chunks. Already indexed Documents are skipped unless `overwrite` is "
        "true. Analysis Runs with the retrieval method also index missing Documents on their "
        "own. Poll GET /renditions/index/status."
    ),
    response_description="The started job.",
    responses={
        409: {
            "description": "Text Extraction, Indexing, a pipeline or an Analysis Run is running."
        },
        502: {"description": "The embedding model or Neo4j is not configured."},
    },
)
async def index_renditions(request: Request, payload: RenditionIndexRequest) -> dict[str, Any]:
    def setup(workspace: Workspace) -> Launch:
        with upstream("Indexing setup"):
            indexer = workspace.indexer()

        def work(operation: Operation) -> dict[str, Any]:
            def on_progress(outcome: IndexOutcome, done: int, total: int) -> None:
                operation.progress(
                    outcome.model_dump(mode="json"), done=done, total=total, current=outcome.doi
                )

            outcomes = indexer.index_many(
                payload.rendition, payload.dois, payload.overwrite, on_progress
            )
            counts = {status: 0 for status in ("indexed", "skipped", "failed")}
            for outcome in outcomes:
                counts[outcome.status] += 1
            return {
                "summary": counts,
                "message": (
                    f"{payload.rendition.value}: {counts['indexed']} indexed, "
                    f"{counts['skipped']} skipped, {counts['failed']} failed."
                ),
            }

        return Launch(
            work,
            fields={
                "rendition": payload.rendition.value,
                "dois": list(payload.dois or []),
                "overwrite": payload.overwrite,
                "done": 0,
                "total": None,
                "recent": [],
                "summary": None,
            },
            message="Indexing started.",
            reply={
                "status": "started",
                "rendition": payload.rendition.value,
                "dois": payload.dois,
                "overwrite": payload.overwrite,
            },
        )

    return await _launch(request, "indexing", setup)


@router.get(
    "/renditions/index/status",
    summary="Get Indexing status",
    description="Progress of the current or last Indexing job.",
)
def index_status(request: Request) -> dict[str, Any]:
    return dict(_operations(request).status("indexing"))


class BenchmarkRequest(BaseModel):
    run_ids: list[str] | None = Field(
        default=None,
        description="Runs to score; empty = the newest completed run per method x Rendition x model.",
    )


@router.post(
    "/benchmark",
    summary="Benchmark Analysis Runs against the Ground Truth",
    description=(
        "Scores each run x Property: Reported precision/recall/F1/accuracy, value precision and "
        "recall within ±5 % (Overpotential, Stability), and the unverified-evidence rate. "
        "Few-shot example Documents are left out. `?format=csv` returns the metrics table, "
        "`?format=documents.csv` the per-Document scores."
    ),
    responses={
        400: {"description": "Unknown run or nothing to benchmark."},
        404: {"description": "No Ground Truth file."},
        502: {"description": "Neo4j failed."},
    },
)
def benchmark_runs(request: Request, payload: BenchmarkRequest, format: str = "json") -> Any:
    if format not in {"json", "csv", "documents.csv"}:
        raise ValueError("format must be json, csv or documents.csv")

    with _workspace(request) as workspace:
        with upstream("Analysis store"):
            workspace.analysis_store()  # first, so a store that cannot be set up is a 502
        with upstream("Benchmark", invalid_request=True):
            service = workspace.benchmark_service()
            report = service.benchmark(payload.run_ids or service.latest_run_ids())
    if format == "json":
        return report.model_dump(mode="json")
    content = rows_to_csv(report) if format == "csv" else documents_to_csv(report)
    name = "benchmark.csv" if format == "csv" else "benchmark_documents.csv"
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@router.post(
    "/pipeline",
    status_code=202,
    summary="Run the full pipeline",
    description=(
        "In the background: Text Extraction of the PDFs in EXTRACTION_SOURCE_ROOT, indexing of the "
        "Rendition Chunks (retrieval), one Analysis Run per method x Rendition and the Benchmark. "
        "Every stage reuses existing Markdown, Chunks and Findings unless told to overwrite. "
        "Poll GET /pipeline/status."
    ),
    responses={
        400: {"description": "No Documents with a PDF, or invalid Prompt Set."},
        404: {"description": "The PDF source folder or a Prompt Set file is missing."},
        409: {
            "description": "A pipeline, an Analysis Run, Text Extraction or Indexing is running."
        },
        502: {
            "description": "Neo4j could not be set up, or the retrieval method is not configured."
        },
    },
)
async def start_pipeline(request: Request, payload: PipelineRequest) -> dict[str, Any]:
    def setup(workspace: Workspace) -> Launch:
        with upstream("Pipeline setup", invalid_request=True):
            service = workspace.pipeline_service()
            for method in payload.methods:
                service.run_service.methods.check(method)
            dois, missing, _ = service.scope(payload)

        report = PipelineReport(id=uuid.uuid4().hex[:12], started_at=_now_iso())

        def work(operation: Operation) -> dict[str, Any]:
            stages: list[dict[str, Any]] = []
            run_ids: list[str] = []

            def progress(stage: str, current: str, done: int, total: int | None) -> None:
                operation.update(stage=stage, current=current, done=done, total=total)

            def on_stage(stage: StageReport) -> None:
                stages.append(stage.model_dump(mode="json"))
                operation.update(stages=list(stages), current=None)

            def on_run_start(run: AnalysisRun) -> None:
                run_ids.append(run.id)
                operation.update(
                    stage="analysis",
                    run_ids=list(run_ids),
                    current=f"{run.method.value}/{run.rendition.value}",
                    done=0,
                    total=run.total,
                )

            events = PipelineEvents(
                on_stage=on_stage,
                on_extraction=lambda o, done, total: progress(
                    "extraction", f"{o.method.value}:{o.source}", done, total
                ),
                on_index=lambda o, done, total: progress("indexing", o.doi, done, total),
                on_run_start=on_run_start,
                on_finding=lambda run, o: progress(
                    "analysis",
                    f"{run.method.value}:{o.doi}:{o.property.value}",
                    len(run.outcomes),
                    run.total,
                ),
            )
            finished = service.run(payload, events, operation.cancelled, report)
            request.app.state.pipeline_report = finished
            return {
                "state": finished.state,
                "message": f"Pipeline {finished.state}.",
                "benchmark": (
                    finished.benchmark.model_dump(mode="json", exclude={"documents"})
                    if finished.benchmark
                    else None
                ),
            }

        return Launch(
            work,
            fields={
                "pipeline_id": report.id,
                "started_at": report.started_at,
                "stage": "extraction",
                "done": 0,
                "total": None,
                "stages": [],
                "run_ids": [],
                "scope": run_scope(payload, service.ground_truth),
            },
            message="Pipeline started.",
            reply={
                "status": "started",
                "pipeline_id": report.id,
                "dois": dois,
                "missing_pdfs": missing,
            },
        )

    return await _launch(request, "pipeline", setup)


@router.get(
    "/pipeline/status",
    summary="Get pipeline status",
    description="Stage, progress, finished stages, run ids and (at the end) the benchmark table.",
)
def pipeline_status(request: Request) -> dict[str, Any]:
    return dict(_operations(request).status("pipeline"))


@router.post(
    "/pipeline/cancel",
    summary="Cancel the running pipeline",
    description="Stops after the file, Document or Finding being worked on; finished work is kept.",
    responses={409: {"description": "No pipeline is running."}},
)
def cancel_pipeline(request: Request) -> dict[str, Any]:
    _operations(request).cancel("pipeline")
    return {
        "status": "cancelling",
        "pipeline_id": _operations(request).status("pipeline").get("pipeline_id"),
    }


# -- Corpus Analysis ------------------------------------------------------------


@router.get(
    "/corpus",
    summary="Corpus Analysis overview",
    description=(
        "How many Documents the Corpus holds and how many are extracted and indexed per "
        "Rendition, every Document whose Text Extraction or Indexing failed (or is Stale), and "
        "the Corpus runs (scope corpus) with the Documents each does not cover. Start a Corpus "
        "Analysis with POST /pipeline and scope corpus."
    ),
)
def corpus_overview(request: Request) -> dict[str, Any]:
    with _workspace(request) as workspace:
        states, index_error = _with_chunk_store(workspace, lambda store: store.index_states())
        documents = workspace.corpus().list_documents(states)
        with upstream("Analysis store"):
            all_runs = workspace.analysis_store().list_runs()
    counts, problems = readiness(documents)
    corpus_dois = [document.doi for document in documents]
    runs = [run for run in all_runs if run.scope == "corpus"]
    payloads = []
    for run in runs:
        payload = _run_payload(run, with_outcomes=False)
        payload["not_covered"] = not_covered(run, corpus_dois)
        payloads.append(payload)
    return {
        "documents": len(documents),
        "readiness": {name: ready.model_dump() for name, ready in counts.items()},
        "problems": [problem.model_dump() for problem in problems],
        "index_error": index_error,
        "runs": payloads,
        "latest_run_ids": latest_corpus_run_ids(runs),
    }


class CorpusExportRequest(BaseModel):
    run_ids: list[str] | None = Field(
        default=None,
        description=(
            "Runs to export; empty = the newest completed Corpus run per method x Rendition x model."
        ),
    )


@router.post(
    "/corpus/export",
    summary="Export a Corpus Analysis",
    description=(
        "`?format=findings.csv`: the Property Findings of all chosen runs, one row per value, "
        "with in_ground_truth and few_shot_example flags. `?format=matrix.csv` (or `matrix` for "
        "JSON): the Reporting Matrix, one row per Document and one column per Property x run, "
        "each cell yes, unverified (Reported, evidence not Verified), no, failed, or empty (not "
        "analysed)."
    ),
    responses={
        400: {"description": "Unknown run, nothing to export, or invalid Prompt Set."},
        502: {"description": "Neo4j failed."},
    },
)
def corpus_export(
    request: Request, payload: CorpusExportRequest, format: str = "findings.csv"
) -> Any:
    if format not in {"findings.csv", "matrix.csv", "matrix"}:
        raise ValueError("format must be findings.csv, matrix.csv or matrix")

    with _workspace(request) as workspace:
        with upstream("Analysis store"):
            store = workspace.analysis_store()
            run_ids = payload.run_ids or latest_corpus_run_ids(store.list_runs())
            found = {run_id: store.get_run(run_id) for run_id in run_ids}
        if not run_ids:
            raise ValueError("no completed Corpus runs to export")
        # Runs named in the body, not the path: an unknown one makes the request invalid.
        unknown = [run_id for run_id, run in found.items() if run is None]
        if unknown:
            raise ValueError(f"No Analysis Run with id {', '.join(unknown)}")
        with upstream("Analysis store"):
            runs = [(run, store.run_findings(run_id)) for run_id, run in found.items()]
        few_shot = workspace.few_shot_dois()
        corpus = workspace.corpus()
    ground_truth = corpus.ground_truth_dois
    if format == "findings.csv":
        content, name = combined_findings_csv(runs, ground_truth, few_shot), "corpus_findings.csv"
    else:
        matrix = reporting_matrix(runs, corpus.pdfs(), ground_truth, few_shot)
        if format == "matrix":
            return matrix.model_dump(mode="json")
        content, name = matrix_to_csv(matrix), "reporting_matrix.csv"
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )
