from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from api.background_operations import (
    BackgroundOperations,
    NotRunning,
    Operation,
    OperationBusy,
    Slot,
)
from core.completion_text import extract_completion_text
from core.doi import load_doi_overrides, normalize_doi, resolve_doi_overrides_path
from core.download_request import DownloadRequest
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
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from service.analysis_methods import MethodBuilder
from service.analysis_run_service import AnalysisRunService
from service.analysis_store import AnalysisStore
from service.benchmark_service import (
    BenchmarkReport,
    BenchmarkService,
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
from service.ground_truth_service import load_ground_truth, resolve_ground_truth_path
from service.markdown_extraction_service import MarkdownExtractionService
from service.neo4j_analysis_store import Neo4jAnalysisStore
from service.neo4j_chunk_store import Neo4jChunkStore
from service.ocr_service import (
    OcrService,
    UnsupportedOcrInputError,
    describe_ocr_unavailable,
)
from service.pipeline_service import (
    PipelineEvents,
    PipelineReport,
    PipelineRequest,
    PipelineService,
    StageReport,
    run_scope,
)
from service.prompt_set_service import (
    PromptSetConflict,
    PromptSetFile,
    excluded_dois,
    load_prompt_sets,
    read_prompt_set_file,
    resolve_prompts_dir,
    save_prompt_set_file,
)
from service.prompt_trial_service import PromptTrialRequest, PromptTrialService
from service.property_asker import PropertyAsker
from service.rendition_index_service import IndexOutcome, RenditionIndexService
from service.rendition_store import RenditionStore
from starlette.concurrency import run_in_threadpool

router = APIRouter()


class SearchRequest(BaseModel):
    query: str = Field(description="Natural-language search text.")
    top_k: int = Field(default=5, ge=1, le=100, description="Number of chunks to return.")


class DefaultModelPromptRequest(BaseModel):
    prompt: str
    system_prompt: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set_download_status(request: Request, **updates: object | None) -> None:
    request.app.state.download_status.update(updates)


def _set_upload_status(request: Request, **updates: object | None) -> None:
    request.app.state.upload_status.update(updates)


EXTRACTION_SOURCE_ROOT_ENV = "EXTRACTION_SOURCE_ROOT"
EXTRACTION_OUTPUT_ROOT_ENV = "EXTRACTION_OUTPUT_ROOT"
DEFAULT_EXTRACTION_SOURCE_ROOT = "/app/data"
DEFAULT_EXTRACTION_OUTPUT_ROOT = "/app/extracted"


def _resolve_under_root(root_env: str, default_root: str, relative: str, label: str) -> Path:
    """Resolve a client-supplied folder inside a server-configured root, or reject it."""
    root = Path(os.getenv(root_env, "").strip() or default_root).resolve()
    candidate = (root / relative.strip()).resolve()
    if not candidate.is_relative_to(root):
        raise HTTPException(
            status_code=400,
            detail=f"{label} must stay inside the configured root ({root_env})",
        )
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
    try:
        download_service, output_file = ZoteroDownloadService.from_download_request(
            download_request
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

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
        raise HTTPException(status_code=502, detail=f"Download failed: {exc}") from exc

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


@router.post(
    "/llm/default-model",
    summary="Prompt the default model",
    description="Sends a prompt to the configured default model and returns the generated text response.",
    response_description="Prompt execution payload containing model metadata and generated response.",
    responses={
        400: {"description": "Prompt input was empty."},
        502: {"description": "Default model invocation failed."},
    },
)
def prompt_default_model(
    request: Request,
    prompt_request: DefaultModelPromptRequest,
) -> dict[str, Any]:
    prompt = prompt_request.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt must not be empty")

    llm_client_service = request.app.state.llm_client_service
    model_name = llm_client_service.default_model

    messages: list[dict[str, str]] = []
    if prompt_request.system_prompt and prompt_request.system_prompt.strip():
        messages.append({"role": "system", "content": prompt_request.system_prompt.strip()})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
    }
    if prompt_request.max_tokens is not None:
        payload["max_tokens"] = prompt_request.max_tokens
    if prompt_request.temperature is not None:
        payload["temperature"] = prompt_request.temperature

    try:
        client = llm_client_service.get_client(model_name=model_name)
        completion = client.chat.completions.create(**payload)
        response_text = extract_completion_text(completion)
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Default model invocation failed: {exc}"
        ) from exc

    return {
        "status": "completed",
        "provider": llm_client_service.default_provider,
        "model": model_name,
        "prompt": prompt,
        "response": response_text,
    }


def _server_corpus() -> CorpusService:
    """The corpus from the server's configured folders, DOI overrides and Ground Truth."""
    try:
        truth = _server_ground_truth()
    except Exception:  # an unreadable workbook must not hide the Documents
        truth = None
    return CorpusService(
        source_root=_resolve_under_root(
            EXTRACTION_SOURCE_ROOT_ENV, DEFAULT_EXTRACTION_SOURCE_ROOT, "", "source root"
        ),
        extracted_root=_resolve_under_root(
            EXTRACTION_OUTPUT_ROOT_ENV, DEFAULT_EXTRACTION_OUTPUT_ROOT, "", "output root"
        ),
        doi_overrides=load_doi_overrides(resolve_doi_overrides_path()),
        ground_truth_dois=truth.dois() if truth else None,
    )


def _with_chunk_store(action):
    """Run `action(chunk_store)` against Neo4j; (result, None) or (None, error message)."""
    store = None
    try:
        store = Neo4jChunkStore()
        return action(store), None
    except Exception as exc:
        return None, str(exc)
    finally:
        if store is not None:
            store.close()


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
def list_documents() -> dict[str, Any]:
    corpus = _server_corpus()
    states, index_error = _with_chunk_store(lambda store: store.index_states())
    documents = corpus.list_documents(states)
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
    responses={404: {"description": "No such Document or Rendition."}},
)
def read_rendition(doi: str, rendition: Rendition) -> PlainTextResponse:
    try:
        path = _server_corpus().rendition_path(doi, rendition)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if path is None:
        raise HTTPException(status_code=404, detail=f"No {rendition.value} Rendition for {doi}")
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
        404: {"description": "No such Document."},
        409: {"description": "A job is running."},
    },
)
def delete_document(request: Request, doi: str) -> dict[str, Any]:
    busy = _operations(request).busy()
    if busy:
        raise HTTPException(status_code=409, detail=f"{busy} is running")
    try:
        result = _server_corpus().delete(doi)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    removed, chunk_error = _with_chunk_store(lambda store: store.delete_document(result["doi"]))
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
        raise HTTPException(status_code=400, detail="At least one file is required")
    if doi and doi.strip() and len(files) > 1:
        raise HTTPException(status_code=400, detail="A DOI can only be given for a single file")

    corpus = _server_corpus()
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
            extraction = _start_extraction(
                request, BatchExtractionRequest(methods=extract, dois=stored)
            )
        except HTTPException as exc:
            extraction = {"status": "not_started", "reason": exc.detail}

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
        raise HTTPException(status_code=400, detail="query must not be empty")

    try:
        embedding_service = EmbeddingService(
            llm_client_service=request.app.state.llm_client_service
        )
        query_embedding = await run_in_threadpool(embedding_service.embed_query, query)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Query embedding failed: {exc}") from exc

    try:
        results = await run_in_threadpool(
            DocumentService().search_chunks, query_embedding, search_request.top_k
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Vector search failed: {exc}") from exc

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
        raise HTTPException(status_code=400, detail="At least one file is required")

    if mode == OcrMode.KIE_SCHEMA and not (response_schema or "").strip():
        raise HTTPException(
            status_code=422,
            detail="mode 'kie_schema' requires a schema_json definition",
        )

    ocr_service = OcrService(llm_client_service=request.app.state.llm_client_service)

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
        400: {
            "description": "A folder escapes its root, the source folder does not exist, "
            "or a DOI has no PDF."
        },
        409: {"description": "An extraction, Indexing, pipeline or Analysis Run job is running."},
    },
)
async def extract_batch(request: Request, payload: BatchExtractionRequest) -> dict[str, Any]:
    return _start_extraction(request, payload)


def _start_extraction(request: Request, payload: BatchExtractionRequest) -> dict[str, Any]:
    """Start a Text Extraction job in the background, or raise the HTTP error that stops it."""
    with _reserve(request, "extraction") as slot:
        source_dir = _resolve_under_root(
            EXTRACTION_SOURCE_ROOT_ENV,
            DEFAULT_EXTRACTION_SOURCE_ROOT,
            payload.source_dir,
            "source_dir",
        )
        output_dir = _resolve_under_root(
            EXTRACTION_OUTPUT_ROOT_ENV,
            DEFAULT_EXTRACTION_OUTPUT_ROOT,
            payload.output_dir,
            "output_dir",
        )
        if not source_dir.is_dir():
            raise HTTPException(status_code=400, detail=f"Source folder not found: {source_dir}")

        pdfs: list[Path] | None = None
        if payload.dois:
            corpus = CorpusService(
                source_root=source_dir,
                extracted_root=output_dir,
                doi_overrides=load_doi_overrides(resolve_doi_overrides_path()),
            )
            available = corpus.pdfs()
            try:
                wanted = list(dict.fromkeys(normalize_doi(d) for d in payload.dois))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            unknown = [doi for doi in wanted if doi not in available]
            if unknown:
                raise HTTPException(status_code=400, detail=f"No PDF for: {', '.join(unknown)}")
            pdfs = [available[doi] for doi in wanted]

        ocr_service = None
        if ExtractionMethod.OCR in payload.methods:
            ocr_service = OcrService(llm_client_service=request.app.state.llm_client_service)
        service = MarkdownExtractionService(ocr_service=ocr_service)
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

        slot.start(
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
        )
    return {
        "status": "started",
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "methods": methods,
        "dois": payload.dois,
        "overwrite": payload.overwrite,
    }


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


def _reserve(request: Request, kind: str) -> Slot:
    """Hold the single job slot for `kind`, or answer 409 when another job has it."""
    try:
        return _operations(request).reserve(kind)
    except OperationBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _server_asker_factory(request: Request):
    llm_client_service = request.app.state.llm_client_service

    def asker_factory(model: str | None) -> PropertyAsker:
        name = model or llm_client_service.default_model
        return PropertyAsker(llm_client_service.get_client(model_name=name), name)

    return asker_factory


def _server_renditions() -> RenditionStore:
    return RenditionStore(
        root=_resolve_under_root(
            EXTRACTION_OUTPUT_ROOT_ENV, DEFAULT_EXTRACTION_OUTPUT_ROOT, "", "output root"
        ),
        doi_overrides=load_doi_overrides(resolve_doi_overrides_path()),
    )


def _server_ground_truth():
    path = resolve_ground_truth_path()
    return load_ground_truth(path) if path.exists() else None


def _server_methods(request: Request, renditions: RenditionStore) -> MethodBuilder:
    """Both Analysis Methods; Retrieval only when the embedding model and Neo4j are configured."""
    try:
        embedder = EmbeddingService(llm_client_service=request.app.state.llm_client_service)
        chunks = Neo4jChunkStore()
    except ValueError:  # no embedding model or no Neo4j password: Prompted only
        return MethodBuilder(renditions)
    return MethodBuilder(renditions, embedder=embedder, chunks=chunks)


def _close_methods(methods: MethodBuilder | None) -> None:
    close = getattr(getattr(methods, "chunks", None), "close", None)
    if close:
        close()


def build_prompt_trial_service(request: Request) -> PromptTrialService:
    """Prompt Trial wiring from the server's configured paths and LLM registry."""
    renditions = _server_renditions()
    return PromptTrialService(
        store=renditions,
        prompts_dir=resolve_prompts_dir(),
        asker_factory=_server_asker_factory(request),
        ground_truth=_server_ground_truth(),
        methods=_server_methods(request, renditions),
    )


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
        400: {"description": "Unknown method or invalid Prompt Set."},
        404: {"description": "The Document has no Markdown Rendition of that kind."},
        502: {"description": "The chat model could not be reached or gave no usable answer."},
    },
)
async def prompt_trial(request: Request, payload: PromptTrialRequest) -> dict[str, Any]:
    service = None
    try:
        service = build_prompt_trial_service(request)
        result = await run_in_threadpool(service.run, payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Prompt Trial failed: {exc}") from exc
    finally:
        _close_methods(getattr(service, "methods", None))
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
        raise HTTPException(status_code=404, detail=f"no Prompt Set for {prop.value}") from exc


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
        raise HTTPException(status_code=404, detail=f"no Prompt Set for {prop.value}") from exc
    except PromptSetConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"cannot write the Prompt Set (is config/prompts mounted read-only?): {exc}",
        ) from exc
    return _prompt_set_detail(saved) | {"previous_version_tag": previous.version_tag}


def build_analysis_store() -> AnalysisStore:
    return Neo4jAnalysisStore()


def build_analysis_run_service(request: Request, store: AnalysisStore) -> AnalysisRunService:
    renditions = _server_renditions()
    return AnalysisRunService(
        renditions=renditions,
        prompts_dir=resolve_prompts_dir(),
        asker_factory=_server_asker_factory(request),
        store=store,
        ground_truth=_server_ground_truth(),
        methods=_server_methods(request, renditions),
    )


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
        400: {"description": "Unknown method, no Documents, or invalid Prompt Set."},
        409: {"description": "An Analysis Run or another job is running."},
        502: {"description": "Neo4j or the chat model could not be set up."},
    },
)
async def start_analysis_run(request: Request, payload: AnalysisRunRequest) -> dict[str, Any]:
    with _reserve(request, "analysis") as slot:
        store = None
        try:
            store = build_analysis_store()
            service = build_analysis_run_service(request, store)
            run, prompt_sets, asker = await run_in_threadpool(service.plan, payload)
        except (ValueError, FileNotFoundError) as exc:
            _close_store(store)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            _close_store(store)
            raise HTTPException(
                status_code=502, detail=f"Analysis Run setup failed: {exc}"
            ) from exc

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

        slot.start(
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
            cleanup=[
                lambda: _close_store(store),
                lambda: _close_methods(getattr(service, "methods", None)),
            ],
        )
    return {"status": "started", "run": _run_payload(run)}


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
    try:
        _operations(request).cancel("analysis")
    except NotRunning as exc:
        raise HTTPException(status_code=409, detail="No Analysis Run is running") from exc
    return {"status": "cancelling", "run_id": _operations(request).status("analysis").get("run_id")}


def _with_store(action):
    store = None
    try:
        store = build_analysis_store()
        return action(store)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Analysis store failed: {exc}") from exc
    finally:
        close = getattr(store, "close", None)
        if close:
            close()


def _require_run(store: AnalysisStore, run_id: str) -> AnalysisRun:
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"No Analysis Run with id {run_id}")
    return run


@router.get("/analysis/runs", summary="List Analysis Runs", description="Newest first.")
def list_analysis_runs() -> dict[str, Any]:
    runs = _with_store(lambda store: store.list_runs())
    return {"runs": [_run_payload(run, with_outcomes=False) for run in runs], "count": len(runs)}


@router.get(
    "/analysis/runs/{run_id}",
    summary="Get an Analysis Run",
    description="The run with the outcome of every Document x Property.",
    responses={404: {"description": "Unknown run."}},
)
def get_analysis_run(run_id: str) -> dict[str, Any]:
    return _run_payload(_with_store(lambda store: _require_run(store, run_id)))


@router.get(
    "/analysis/runs/{run_id}/findings",
    summary="Get a run's Property Findings",
    responses={404: {"description": "Unknown run."}},
)
def get_analysis_run_findings(run_id: str) -> dict[str, Any]:
    def load(store: AnalysisStore):
        run = _require_run(store, run_id)
        return run, store.run_findings(run_id)

    run, findings = _with_store(load)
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
def get_analysis_run_findings_csv(run_id: str) -> Response:
    def load(store: AnalysisStore):
        run = _require_run(store, run_id)
        return run, store.run_findings(run_id)

    run, findings = _with_store(load)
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


def build_rendition_index_service(request: Request) -> RenditionIndexService:
    renditions = _server_renditions()
    methods = _server_methods(request, renditions)
    return methods.indexer()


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
        409: {"description": "An extraction, Indexing, pipeline or Analysis Run job is running."},
        502: {"description": "The embedding model or Neo4j is not configured."},
    },
)
async def index_renditions(request: Request, payload: RenditionIndexRequest) -> dict[str, Any]:
    with _reserve(request, "indexing") as slot:
        try:
            indexer = build_rendition_index_service(request)
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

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

        slot.start(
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
            cleanup=[lambda: _close_store(getattr(indexer, "chunks", None))],
        )
    return {
        "status": "started",
        "rendition": payload.rendition.value,
        "dois": payload.dois,
        "overwrite": payload.overwrite,
    }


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


def build_benchmark_service(store: AnalysisStore) -> BenchmarkService:
    truth = _server_ground_truth()
    if truth is None:
        raise FileNotFoundError(f"no Ground Truth at {resolve_ground_truth_path()}")
    excluded = excluded_dois(load_prompt_sets(resolve_prompts_dir()).values())
    return BenchmarkService(store, truth, excluded)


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
def benchmark_runs(payload: BenchmarkRequest, format: str = "json") -> Any:
    if format not in {"json", "csv", "documents.csv"}:
        raise HTTPException(status_code=400, detail="format must be json, csv or documents.csv")

    def score(store: AnalysisStore) -> BenchmarkReport:
        try:
            service = build_benchmark_service(store)
            return service.benchmark(payload.run_ids or service.latest_run_ids())
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    report = _with_store(score)
    if format == "json":
        return report.model_dump(mode="json")
    content = rows_to_csv(report) if format == "csv" else documents_to_csv(report)
    name = "benchmark.csv" if format == "csv" else "benchmark_documents.csv"
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


def build_pipeline_service(request: Request, store: AnalysisStore) -> PipelineService:
    """Pipeline wiring from the server's configured folders, models and Neo4j."""
    llm_client_service = request.app.state.llm_client_service

    def extractor_factory(methods: list[ExtractionMethod]) -> MarkdownExtractionService:
        ocr = None
        if ExtractionMethod.OCR in methods:
            ocr = OcrService(llm_client_service=llm_client_service)
        return MarkdownExtractionService(ocr_service=ocr)

    run_service = build_analysis_run_service(request, store)
    return PipelineService(
        source_dir=_resolve_under_root(
            EXTRACTION_SOURCE_ROOT_ENV, DEFAULT_EXTRACTION_SOURCE_ROOT, "", "source root"
        ),
        extracted_root=run_service.renditions.root,
        extractor_factory=extractor_factory,
        run_service=run_service,
        ground_truth=run_service.ground_truth,
        prompts_dir=resolve_prompts_dir(),
        doi_overrides=run_service.renditions.doi_overrides,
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
        400: {"description": "No Documents with a PDF, or a method that cannot be set up."},
        409: {"description": "A pipeline, Analysis Run, extraction or Indexing job is running."},
        502: {"description": "Neo4j could not be set up."},
    },
)
async def start_pipeline(request: Request, payload: PipelineRequest) -> dict[str, Any]:
    with _reserve(request, "pipeline") as slot:
        store = None
        try:
            store = build_analysis_store()
            service = build_pipeline_service(request, store)
            for method in payload.methods:
                service.run_service.methods.check(method)
            dois, missing, _ = await run_in_threadpool(service.scope, payload)
        except (ValueError, FileNotFoundError) as exc:
            _close_store(store)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            _close_store(store)
            raise
        except Exception as exc:
            _close_store(store)
            raise HTTPException(status_code=502, detail=f"Pipeline setup failed: {exc}") from exc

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

        slot.start(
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
            cleanup=[
                lambda: _close_store(store),
                lambda: _close_methods(service.run_service.methods),
            ],
        )
    return {"status": "started", "pipeline_id": report.id, "dois": dois, "missing_pdfs": missing}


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
    try:
        _operations(request).cancel("pipeline")
    except NotRunning as exc:
        raise HTTPException(status_code=409, detail="No pipeline is running") from exc
    return {
        "status": "cancelling",
        "pipeline_id": _operations(request).status("pipeline").get("pipeline_id"),
    }


# -- Corpus Analysis ------------------------------------------------------------


def _few_shot_dois() -> set[str]:
    return excluded_dois(load_prompt_sets(resolve_prompts_dir()).values())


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
def corpus_overview() -> dict[str, Any]:
    corpus = _server_corpus()
    states, index_error = _with_chunk_store(lambda store: store.index_states())
    documents = corpus.list_documents(states)
    counts, problems = readiness(documents)
    corpus_dois = [document.doi for document in documents]
    runs = [run for run in _with_store(lambda store: store.list_runs()) if run.scope == "corpus"]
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
def corpus_export(payload: CorpusExportRequest, format: str = "findings.csv") -> Any:
    if format not in {"findings.csv", "matrix.csv", "matrix"}:
        raise HTTPException(
            status_code=400, detail="format must be findings.csv, matrix.csv or matrix"
        )

    def load(store: AnalysisStore):
        run_ids = payload.run_ids or latest_corpus_run_ids(store.list_runs())
        if not run_ids:
            raise HTTPException(status_code=400, detail="no completed Corpus runs to export")
        return [(_require_run(store, run_id), store.run_findings(run_id)) for run_id in run_ids]

    try:
        runs = _with_store(load)
    except HTTPException as exc:
        if exc.status_code == 404:
            raise HTTPException(status_code=400, detail=exc.detail) from exc
        raise
    try:
        few_shot = _few_shot_dois()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    corpus = _server_corpus()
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


def _close_store(store: Any) -> None:
    close = getattr(store, "close", None)
    if close:
        close()
