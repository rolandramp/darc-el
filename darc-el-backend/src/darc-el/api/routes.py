from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from core.property_analysis import AnalysisRun
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from infra.background_operations import (
    BackgroundOperations,
    Launch,
    Operation,
)
from infra.errors import upstream
from service.pipeline_service import (
    PipelineEvents,
    PipelineReport,
    PipelineRequest,
    StageReport,
    run_scope,
)
from starlette.concurrency import run_in_threadpool
from text_extraction import (
    OcrMode,
    UnsupportedOcrInputError,
    describe_ocr_unavailable,
)
from workspace import Workspace

router = APIRouter()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _workspace(request: Request) -> Workspace:
    """A fresh Workspace for this request; whoever takes it closes it."""
    return request.app.state.workspace()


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


def _operations(request: Request) -> BackgroundOperations:
    return request.app.state.operations


async def _launch(
    request: Request, kind: str, setup: Callable[[Workspace], Launch]
) -> dict[str, Any]:
    """Start a Background Operation that works with its own Workspace."""
    return await _operations(request).launch(kind, request.app.state.workspace, setup)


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
