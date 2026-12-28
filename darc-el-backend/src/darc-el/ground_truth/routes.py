"""HTTP routes of Ground Truth: its status, download, replace, restore and delete."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import FileResponse
from infra.errors import NotFound
from starlette.concurrency import run_in_threadpool

from .file_reader import MAX_UPLOAD_BYTES
from .workbook_file import XLSX_MEDIA_TYPE

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

router = APIRouter()


def _workspace(request: Request) -> AbstractContextManager[Any]:
    """A fresh Workspace for this request; whoever takes it closes it."""
    return request.app.state.workspace()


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
