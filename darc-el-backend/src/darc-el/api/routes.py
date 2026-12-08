from __future__ import annotations

import asyncio
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.completion_text import extract_completion_text
from core.document_ingestion import DocumentIngestionRecord
from core.doi import load_doi_overrides, resolve_doi_overrides_path
from core.download_request import DownloadRequest
from core.extraction import BatchExtractionRequest, ExtractionMethod, FileOutcome
from core.ocr_request import OcrMode
from core.property_analysis import (
    AnalysisRun,
    AnalysisRunRequest,
    FindingOutcome,
    Rendition,
)
from core.version import backend_version
from fastapi import APIRouter, Body, File, Form, HTTPException, Request, Response, UploadFile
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
from service.document_service import (  # type: ignore[import-not-found]
    DocumentService,
    UnsupportedDocumentTypeError,
)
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
)
from service.prompt_set_service import excluded_dois, load_prompt_sets, resolve_prompts_dir
from service.prompt_trial_service import PromptTrialRequest, PromptTrialService
from service.property_asker import PropertyAsker
from service.rendition_index_service import RenditionIndexService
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
RECENT_OUTCOME_LIMIT = 20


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


@router.get(
    "/documents",
    summary="List ingested documents",
    description="Returns currently ingested document records from Neo4j.",
    response_description="Document list and total count.",
)
def list_documents() -> dict[str, Any]:
    document_service = DocumentService()
    documents = document_service.list_documents()
    return {
        "documents": documents,
        "count": len(documents),
    }


@router.delete(
    "/documents/{file_name}",
    summary="Delete ingested documents by file name",
    description="Deletes all ingested document records with the provided file name.",
    response_description="Deletion status payload.",
    responses={
        404: {"description": "No matching document records were found."},
    },
)
def delete_document(file_name: str) -> dict[str, Any]:
    document_service = DocumentService()
    result = document_service.delete_document(file_name)
    if not result.get("deleted"):
        raise HTTPException(
            status_code=404, detail=f"No documents found for file name: {file_name}"
        )
    return result


@router.post(
    "/upload",
    summary="Upload and ingest documents",
    description=(
        "Accepts one or more files, parses document text into chunks, and ingests the "
        "resulting records into Neo4j."
    ),
    response_description="Upload and ingestion results per file plus Neo4j ingestion summary.",
    responses={
        400: {"description": "No files were supplied."},
        502: {"description": "Document parsing or Neo4j ingestion failed."},
    },
)
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(..., description="One or more files to parse and ingest."),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required")

    document_service = DocumentService()

    _set_upload_status(
        request,
        state="running",
        updated_at=_now_iso(),
        item_count=len(files),
        message="Upload in progress.",
    )

    records: list[DocumentIngestionRecord] = []
    file_results: list[dict[str, Any]] = []
    for upload_file in files:
        file_name = upload_file.filename or "uploaded-file"
        try:
            data = await upload_file.read()
            record = document_service.ingest_upload(
                file_name,
                upload_file.content_type,
                data,
            )
            records.append(record)
            file_results.append(
                {
                    "file_name": record.file_name,
                    "status": "parsed",
                    "source_type": record.source_type,
                    "chunk_count": len(record.chunks),
                }
            )
        except UnsupportedDocumentTypeError as exc:
            file_results.append(
                {
                    "file_name": file_name,
                    "status": "error",
                    "error": str(exc),
                }
            )
        except Exception as exc:
            file_results.append(
                {
                    "file_name": file_name,
                    "status": "error",
                    "error": f"Upload parsing failed: {exc}",
                }
            )

    embedding_result: dict[str, Any] = {"status": "skipped", "chunk_count": 0}
    if records:
        # Embedding failures do not block ingestion: the text is still stored and
        # the documents can be re-uploaded once the embed server is back.
        try:
            embedding_service = EmbeddingService(
                llm_client_service=request.app.state.llm_client_service
            )
            embedded_count = await run_in_threadpool(embedding_service.embed_records, records)
            embedding_result = {
                "status": "completed",
                "model": embedding_service.model_name,
                "chunk_count": embedded_count,
            }
        except Exception as exc:
            for record in records:
                for chunk in record.chunks:
                    chunk.embedding = None
            embedding_result = {"status": "failed", "chunk_count": 0, "error": str(exc)}

    neo4j_results: list[dict[str, Any]] = []
    if records:
        try:
            neo4j_results = document_service.ingest_records(records)
        except Exception as exc:
            _set_upload_status(request, state="failed", updated_at=_now_iso(), message=str(exc))
            raise HTTPException(status_code=502, detail=f"Neo4j ingestion failed: {exc}") from exc

    parsed_count = len(records)
    failed_count = len(file_results) - parsed_count
    total_count = len(files)

    if parsed_count == 0:
        response_status = "failed"
        upload_state = "failed"
        message = "No files were parsed successfully."
    elif failed_count > 0:
        response_status = "partial"
        upload_state = "partial"
        message = f"Uploaded {parsed_count} of {total_count} file(s); {failed_count} failed."
    else:
        response_status = "completed"
        upload_state = "completed"
        message = f"Uploaded {parsed_count} file(s)."
    if embedding_result["status"] == "failed":
        message += " Embedding failed; chunks were stored without vectors."

    _set_upload_status(
        request,
        state=upload_state,
        updated_at=_now_iso(),
        item_count=parsed_count,
        message=message,
    )

    return {
        "status": response_status,
        "file_count": total_count,
        "parsed_count": parsed_count,
        "failed_count": failed_count,
        "files": file_results,
        "embedding": embedding_result,
        "neo4j": neo4j_results,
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
        "Starts a background job that turns every PDF in `source_dir` into Markdown, one file per "
        "PDF and method, at `<output_dir>/<method>/<stem>.md`. Paths are relative to the "
        "EXTRACTION_SOURCE_ROOT and EXTRACTION_OUTPUT_ROOT folders. Existing files are skipped "
        "unless `overwrite` is true. Poll GET /extract/status for progress."
    ),
    response_description="The started job.",
    responses={
        400: {"description": "A folder escapes its root, or the source folder does not exist."},
        409: {"description": "An extraction job is already running."},
    },
)
async def extract_batch(request: Request, payload: BatchExtractionRequest) -> dict[str, Any]:
    status_state = request.app.state.extraction_status
    if status_state.get("state") == "running":
        raise HTTPException(status_code=409, detail="An extraction job is already running")
    if _pipeline_running(request):
        raise HTTPException(status_code=409, detail="A pipeline is running")

    source_dir = _resolve_under_root(
        EXTRACTION_SOURCE_ROOT_ENV, DEFAULT_EXTRACTION_SOURCE_ROOT, payload.source_dir, "source_dir"
    )
    output_dir = _resolve_under_root(
        EXTRACTION_OUTPUT_ROOT_ENV, DEFAULT_EXTRACTION_OUTPUT_ROOT, payload.output_dir, "output_dir"
    )
    if not source_dir.is_dir():
        raise HTTPException(status_code=400, detail=f"Source folder not found: {source_dir}")

    ocr_service = None
    if ExtractionMethod.OCR in payload.methods:
        ocr_service = OcrService(llm_client_service=request.app.state.llm_client_service)
    service = MarkdownExtractionService(ocr_service=ocr_service)

    methods = [method.value for method in payload.methods]
    status_state.clear()
    status_state.update(
        state="running",
        started_at=_now_iso(),
        updated_at=_now_iso(),
        finished_at=None,
        source_dir=str(source_dir),
        output_dir=str(output_dir),
        methods=methods,
        overwrite=payload.overwrite,
        done=0,
        total=None,
        current=None,
        recent=[],
        summary=None,
        message="Extraction started.",
    )

    def on_progress(outcome: FileOutcome, done: int, total: int) -> None:
        recent = [outcome.model_dump(mode="json"), *status_state.get("recent", [])]
        status_state.update(
            done=done,
            total=total,
            current=f"{outcome.method.value}:{outcome.source}",
            recent=recent[:RECENT_OUTCOME_LIMIT],
            updated_at=_now_iso(),
        )

    async def run_job() -> None:
        try:
            report = await run_in_threadpool(
                service.extract_directory,
                source_dir,
                output_dir,
                payload.methods,
                payload.overwrite,
                on_progress,
            )
        except Exception as exc:
            status_state.update(
                state="failed",
                finished_at=_now_iso(),
                updated_at=_now_iso(),
                message=f"Extraction failed: {exc}",
            )
            return
        summary = report.summary()
        status_state.update(
            state="completed",
            finished_at=_now_iso(),
            updated_at=_now_iso(),
            current=None,
            summary=summary,
            message=(
                f"{summary['written']} written, {summary['skipped']} skipped, "
                f"{summary['failed']} failed. Full report: {output_dir / '_report.json'}"
            ),
        )

    # Keep a reference so the task is not garbage-collected mid-run.
    request.app.state.extraction_task = asyncio.create_task(run_job())
    return {
        "status": "started",
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "methods": methods,
        "overwrite": payload.overwrite,
    }


@router.get(
    "/extract/status",
    summary="Get extraction status",
    description="Progress of the current or last PDF-to-Markdown extraction job.",
    response_description="Extraction job status.",
)
def extract_status(request: Request) -> dict[str, Any]:
    return dict(request.app.state.extraction_status)


def _pipeline_running(request: Request) -> bool:
    status = getattr(request.app.state, "pipeline_status", None) or {}
    return status.get("state") == "running"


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
        409: {"description": "An Analysis Run is already running."},
        502: {"description": "Neo4j or the chat model could not be set up."},
    },
)
async def start_analysis_run(request: Request, payload: AnalysisRunRequest) -> dict[str, Any]:
    status_state = request.app.state.analysis_status
    if status_state.get("state") == "running":
        raise HTTPException(status_code=409, detail="An Analysis Run is already running")
    if _pipeline_running(request):
        raise HTTPException(status_code=409, detail="A pipeline is running")
    try:
        store = build_analysis_store()
        service = build_analysis_run_service(request, store)
        run, prompt_sets, asker = await run_in_threadpool(service.plan, payload)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Analysis Run setup failed: {exc}") from exc

    cancel = request.app.state.analysis_cancel
    cancel.clear()
    status_state.clear()
    status_state.update(
        state="running",
        run_id=run.id,
        started_at=run.started_at,
        updated_at=_now_iso(),
        finished_at=None,
        method=run.method.value,
        rendition=run.rendition.value,
        model=run.model,
        done=0,
        total=run.total,
        current=None,
        recent=[],
        summary=None,
        message="Analysis Run started.",
    )

    def on_progress(current: AnalysisRun, outcome: FindingOutcome) -> None:
        recent = [outcome.model_dump(mode="json"), *status_state.get("recent", [])]
        status_state.update(
            done=len(current.outcomes),
            current=f"{outcome.doi}:{outcome.property.value}",
            recent=recent[:RECENT_OUTCOME_LIMIT],
            updated_at=_now_iso(),
        )

    async def run_job() -> None:
        try:
            finished = await run_in_threadpool(
                service.execute,
                run,
                prompt_sets,
                asker,
                payload.overwrite,
                on_progress,
                cancel.is_set,
            )
            status_state.update(
                state=finished.state,
                summary=finished.summary(),
                message=finished.message,
            )
        except Exception as exc:  # the store failed while saving the run itself
            status_state.update(state="failed", message=f"Analysis Run failed: {exc}")
        finally:
            status_state.update(finished_at=_now_iso(), updated_at=_now_iso(), current=None)
            close = getattr(store, "close", None)
            if close:
                close()
            _close_methods(getattr(service, "methods", None))

    request.app.state.analysis_task = asyncio.create_task(run_job())
    return {"status": "started", "run": _run_payload(run)}


@router.get(
    "/analysis/status",
    summary="Get Analysis Run status",
    description="Progress of the current or last Analysis Run.",
)
def analysis_status(request: Request) -> dict[str, Any]:
    return dict(request.app.state.analysis_status)


@router.post(
    "/analysis/runs/cancel",
    summary="Cancel the running Analysis Run",
    description="Stops the run after the Finding it is working on; stored Findings are kept.",
    responses={409: {"description": "No Analysis Run is running."}},
)
def cancel_analysis_run(request: Request) -> dict[str, Any]:
    if request.app.state.analysis_status.get("state") != "running":
        raise HTTPException(status_code=409, detail="No Analysis Run is running")
    request.app.state.analysis_cancel.set()
    return {"status": "cancelling", "run_id": request.app.state.analysis_status.get("run_id")}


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
    summary="Index Markdown Renditions for the Retrieval Method",
    description=(
        "Cuts each Document's Markdown Rendition into page-bound Chunks (back matter removed), "
        "embeds them and stores them in Neo4j, replacing that Rendition's earlier Chunks. "
        "Already indexed Documents are skipped unless `overwrite` is true. Analysis Runs with "
        "the retrieval method also index missing Documents on their own."
    ),
    response_description="One outcome per Document.",
    responses={502: {"description": "The embedding model or Neo4j is not configured."}},
)
async def index_renditions(request: Request, payload: RenditionIndexRequest) -> dict[str, Any]:
    indexer = None
    try:
        indexer = build_rendition_index_service(request)
        outcomes = await run_in_threadpool(
            indexer.index_many, payload.rendition, payload.dois, payload.overwrite
        )
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        close = getattr(getattr(indexer, "chunks", None), "close", None)
        if close:
            close()
    counts = {status: 0 for status in ("indexed", "skipped", "failed")}
    for outcome in outcomes:
        counts[outcome.status] += 1
    return {
        "rendition": payload.rendition.value,
        "summary": counts,
        "outcomes": [outcome.model_dump(mode="json") for outcome in outcomes],
    }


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
        409: {"description": "A pipeline, Analysis Run or extraction job is running."},
        502: {"description": "Neo4j could not be set up."},
    },
)
async def start_pipeline(request: Request, payload: PipelineRequest) -> dict[str, Any]:
    status_state = request.app.state.pipeline_status
    busy = (
        _pipeline_running(request)
        or request.app.state.analysis_status.get("state") == "running"
        or request.app.state.extraction_status.get("state") == "running"
    )
    if busy:
        raise HTTPException(
            status_code=409, detail="A pipeline, Analysis Run or extraction job is running"
        )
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
    cancel = request.app.state.pipeline_cancel
    cancel.clear()
    status_state.clear()
    status_state.update(
        state="running",
        pipeline_id=report.id,
        started_at=report.started_at,
        updated_at=_now_iso(),
        finished_at=None,
        stage="extraction",
        current=None,
        done=0,
        total=None,
        stages=[],
        run_ids=[],
        message="Pipeline started.",
    )

    def progress(stage: str, current: str, done: int, total: int | None) -> None:
        status_state.update(
            stage=stage, current=current, done=done, total=total, updated_at=_now_iso()
        )

    def on_stage(stage: StageReport) -> None:
        stages = [*status_state.get("stages", []), stage.model_dump(mode="json")]
        status_state.update(stages=stages, current=None, updated_at=_now_iso())

    def on_run_start(run: AnalysisRun) -> None:
        status_state.update(
            stage="analysis",
            run_ids=[*status_state.get("run_ids", []), run.id],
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

    async def run_job() -> None:
        try:
            finished = await run_in_threadpool(service.run, payload, events, cancel.is_set, report)
            request.app.state.pipeline_report = finished
            status_state.update(
                state=finished.state,
                message=f"Pipeline {finished.state}.",
                benchmark=(
                    finished.benchmark.model_dump(mode="json", exclude={"documents"})
                    if finished.benchmark
                    else None
                ),
            )
        except Exception as exc:
            status_state.update(state="failed", message=f"Pipeline failed: {exc}")
        finally:
            status_state.update(finished_at=_now_iso(), updated_at=_now_iso(), current=None)
            _close_store(store)
            _close_methods(service.run_service.methods)

    request.app.state.pipeline_task = asyncio.create_task(run_job())
    return {"status": "started", "pipeline_id": report.id, "dois": dois, "missing_pdfs": missing}


@router.get(
    "/pipeline/status",
    summary="Get pipeline status",
    description="Stage, progress, finished stages, run ids and (at the end) the benchmark table.",
)
def pipeline_status(request: Request) -> dict[str, Any]:
    return dict(request.app.state.pipeline_status)


@router.post(
    "/pipeline/cancel",
    summary="Cancel the running pipeline",
    description="Stops after the file, Document or Finding being worked on; finished work is kept.",
    responses={409: {"description": "No pipeline is running."}},
)
def cancel_pipeline(request: Request) -> dict[str, Any]:
    if not _pipeline_running(request):
        raise HTTPException(status_code=409, detail="No pipeline is running")
    request.app.state.pipeline_cancel.set()
    return {
        "status": "cancelling",
        "pipeline_id": request.app.state.pipeline_status.get("pipeline_id"),
    }


def _close_store(store: Any) -> None:
    close = getattr(store, "close", None)
    if close:
        close()
