from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.completion_text import extract_completion_text
from core.document_ingestion import DocumentIngestionRecord
from core.doi import load_doi_overrides, resolve_doi_overrides_path
from core.download_request import DownloadRequest
from core.extraction import BatchExtractionRequest, ExtractionMethod, FileOutcome
from core.ocr_request import OcrMode
from fastapi import APIRouter, Body, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from service.document_service import (  # type: ignore[import-not-found]
    DocumentService,
    UnsupportedDocumentTypeError,
)
from service.download_service import ZoteroDownloadService
from service.embedding_service import EmbeddingService
from service.ground_truth_service import load_ground_truth, resolve_ground_truth_path
from service.markdown_extraction_service import MarkdownExtractionService
from service.ocr_service import (
    OcrService,
    UnsupportedOcrInputError,
    describe_ocr_unavailable,
)
from service.prompt_set_service import resolve_prompts_dir
from service.prompt_trial_service import PromptTrialRequest, PromptTrialService
from service.property_asker import PropertyAsker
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
    description="Returns a lightweight service health indicator.",
    response_description="Service health status.",
)
def health() -> dict[str, str]:
    return {"status": "ok"}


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
        raise HTTPException(status_code=502, detail=f"Default model invocation failed: {exc}") from exc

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
        raise HTTPException(status_code=404, detail=f"No documents found for file name: {file_name}")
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
        embedding_service = EmbeddingService(llm_client_service=request.app.state.llm_client_service)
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


def build_prompt_trial_service(request: Request) -> PromptTrialService:
    """Prompt Trial wiring from the server's configured paths and LLM registry."""
    llm_client_service = request.app.state.llm_client_service

    def asker_factory(model: str | None) -> PropertyAsker:
        name = model or llm_client_service.default_model
        return PropertyAsker(llm_client_service.get_client(model_name=name), name)

    ground_truth_path = resolve_ground_truth_path()
    return PromptTrialService(
        store=RenditionStore(
            root=_resolve_under_root(
                EXTRACTION_OUTPUT_ROOT_ENV, DEFAULT_EXTRACTION_OUTPUT_ROOT, "", "output root"
            ),
            doi_overrides=load_doi_overrides(resolve_doi_overrides_path()),
        ),
        prompts_dir=resolve_prompts_dir(),
        asker_factory=asker_factory,
        ground_truth=load_ground_truth(ground_truth_path) if ground_truth_path.exists() else None,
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
    try:
        service = build_prompt_trial_service(request)
        result = await run_in_threadpool(service.run, payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Prompt Trial failed: {exc}") from exc
    return result.model_dump(mode="json")
