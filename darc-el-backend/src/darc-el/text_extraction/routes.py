"""HTTP routes of Text Extraction: start a batch, read its status, read the figures of existing
`ocr` Renditions, transcribe uploads with OCR."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from .figure_operation import FIGURES_KIND, FigureReadingRequest, start_figures
from .models import BatchExtractionRequest, ExtractionMethod
from .ocr import UnsupportedOcrInputError, describe_ocr_unavailable
from .ocr_request import OcrMode
from .operation import KIND, start

router = APIRouter()


def _workspace(request: Request) -> AbstractContextManager[Any]:
    """A fresh Workspace for this request; whoever takes it closes it."""
    return request.app.state.workspace()


@router.post(
    "/extract/batch",
    status_code=202,
    summary="Extract PDFs to Markdown",
    description=(
        "Starts a Background Operation that turns every PDF in `source_dir` (or only the Documents in "
        "`dois`) into Markdown, one file per PDF and method, in a folder per method under `output_dir`. "
        "Paths are relative to the EXTRACTION_SOURCE_ROOT and EXTRACTION_OUTPUT_ROOT folders. "
        "Existing files are skipped unless `overwrite` is true. Outcomes are merged into "
        "`<output_dir>/_report.json`. `temperature`, `max_tokens` and `request_timeout` override "
        "the OCR model's registry values for `ocr` and `ocr_figures` only; the effective values are reported under "
        "`ocr`, next to `model`. `ocr_figures` is the `ocr` text with the values printed in its "
        "figures added; a Document without an `ocr` file gets one first. Poll GET /extract/status for progress."
    ),
    response_description="The started Background Operation.",
    responses={
        400: {"description": "A folder escapes its root, or a DOI has no PDF."},
        404: {"description": "The source folder does not exist."},
        409: {
            "description": "Text Extraction, Indexing, a pipeline or an Analysis Run is running."
        },
    },
)
async def extract_batch(request: Request, payload: BatchExtractionRequest) -> dict[str, Any]:
    return await _launch(request, payload)


@router.get(
    "/extract/status",
    summary="Get extraction status",
    description="Progress of the current or last Text Extraction.",
    response_description="Text Extraction status.",
)
def extract_status(request: Request) -> dict[str, Any]:
    return dict(request.app.state.operations.status(KIND))


@router.post(
    "/extract/figures",
    status_code=202,
    summary="Read figures",
    description=(
        "Starts a Background Operation that makes the `ocr_figures` Rendition of the Documents with an "
        "`ocr` one (or only of `dois`): that text with the values printed in its figures added. "
        "OCR is not repeated, and the `ocr` Rendition and its Chunk Sets stay as they are. A Document "
        "is written once all its figures are done. Documents already done are skipped, unless "
        "their OCR was repeated since: they are then made again. In the others only the images "
        "that could not be read are tried again. Poll "
        "GET /extract/figures/status."
    ),
    response_description="The started Background Operation.",
    responses={
        400: {"description": "A requested Document has no `ocr` Rendition or no PDF."},
        409: {"description": "A Background Operation is running."},
    },
)
async def read_figures(request: Request, payload: FigureReadingRequest) -> dict[str, Any]:
    state = request.app.state
    return await state.operations.launch(FIGURES_KIND, state.workspace, start_figures(payload))


@router.get(
    "/extract/figures/status",
    summary="Get the status of reading figures",
    description="Progress of the current or last Background Operation that read figures.",
)
def read_figures_status(request: Request) -> dict[str, Any]:
    return dict(request.app.state.operations.status(FIGURES_KIND))


@router.post(
    "/extract/figures/cancel",
    summary="Cancel reading figures",
    description=(
        "Stops after the figure being read. Finished Documents are kept, the one being worked on "
        "stays as it was."
    ),
    responses={409: {"description": "No figures are being read."}},
)
def cancel_read_figures(request: Request) -> dict[str, Any]:
    request.app.state.operations.cancel(FIGURES_KIND)
    return {"status": "cancelling"}


async def start_text_extraction(
    request: Request, methods: list[str], dois: list[str]
) -> dict[str, Any]:
    """Start Text Extraction of these Documents, e.g. right after they were uploaded.

    The app's setup hands this to the Corpus routes as `app.state.start_text_extraction`."""
    payload = BatchExtractionRequest(
        methods=[ExtractionMethod(method) for method in methods],
        dois=dois,
    )
    return await _launch(request, payload)


async def _launch(request: Request, payload: BatchExtractionRequest) -> dict[str, Any]:
    """Start Text Extraction as the server's Background Operation, with its own Workspace."""
    state = request.app.state
    return await state.operations.launch(KIND, state.workspace, start(payload))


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
