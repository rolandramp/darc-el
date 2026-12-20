"""HTTP routes of Analysis: Prompt Trials, listing, reading and saving the Prompt Sets, and
Analysis Runs (start, status, cancel, list, read, delete, and their Findings as JSON and CSV)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from infra.background_operations import OperationBusy
from infra.errors import NotConfigured, NotFound, upstream
from infra.neo4j import Neo4jConnection
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from vocabulary import Property

from .export import findings_to_csv
from .models import AnalysisRun, AnalysisRunRequest
from .operation import KIND, run_payload, start
from .prompt_archive import (
    MAX_FILE_BYTES,
    MAX_ZIP_BYTES,
    ArchiveInvalid,
    UploadTooLarge,
    decode_upload,
    file_name,
    read_zip,
    write_zip,
)
from .prompt_sets import PromptSetRepository, PromptSetVersion, SaveResult
from .prompt_store import Neo4jPromptSetRepository
from .store import AnalysisStore
from .trial import PromptTrialRequest

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

router = APIRouter()


def _workspace(request: Request) -> AbstractContextManager[Any]:
    """A fresh Workspace for this request; whoever takes it closes it."""
    return request.app.state.workspace()


@router.post(
    "/analysis/trial",
    summary="Prompt Trial",
    description=(
        "Runs one Prompt Set on one Document's Markdown Rendition and returns the Property "
        "Finding next to the Ground Truth, with the answer for every page. Nothing is stored. "
        "It uses the version of the Property's Prompt Set named by `version`, or the latest "
        "when that is empty; use it to tailor them."
    ),
    response_description="Finding, expected Ground Truth values and per-page answers.",
    responses={
        400: {"description": "Invalid Prompt Set."},
        404: {
            "description": "No Markdown Rendition of that kind, no Prompt Set, "
            "or no version with that number."
        },
        502: {
            "description": "The chat model could not be reached or gave no usable answer, "
            "or the retrieval method is not configured."
        },
        503: {"description": "Neo4j, which holds the Prompt Sets, cannot be reached."},
    },
)
async def prompt_trial(request: Request, payload: PromptTrialRequest) -> dict[str, Any]:
    with _workspace(request) as workspace, upstream("Prompt Trial", invalid_request=True):
        service = workspace.prompt_trial_service()
        result = await run_in_threadpool(service.run, payload)
    return result.model_dump(mode="json")


# -- Prompt Sets --------------------------------------------------------------------------------


def prompt_set_repository(request: Request) -> Iterator[PromptSetRepository]:
    """The Prompt Set versions in the server's Neo4j, seeded from config/prompts on first use.
    Tests override this dependency with the in-memory repository."""
    with _workspace(request) as workspace:
        doi_overrides = workspace.doi_overrides
    try:
        connection = Neo4jConnection(doi_overrides=doi_overrides)
    except ValueError as exc:  # no password: Neo4j is not set up for this server
        raise NotConfigured(str(exc)) from exc
    repository = Neo4jPromptSetRepository(connection)
    try:
        yield repository
    finally:
        repository.close()


Repository = Annotated[PromptSetRepository, Depends(prompt_set_repository)]

_NO_VERSION = {
    "number": None,
    "tag": None,
    "fingerprint": None,
    "created_at": None,
    "note": None,
}


def _version_metadata(version: PromptSetVersion) -> dict[str, Any]:
    return {
        "property": version.property.value,
        "number": version.number,
        "tag": version.tag,
        "fingerprint": version.fingerprint,
        "created_at": version.created_at,
        "note": version.note,
    }


def _version_summary(version: PromptSetVersion) -> dict[str, Any]:
    return _version_metadata(version) | {
        "examples": len(version.prompt_set.examples),
        "retrieval_queries": len(version.prompt_set.retrieval_queries),
        "error": None,
    }


@router.get(
    "/prompt-sets",
    summary="List Prompt Sets",
    description=(
        "The latest Prompt Set Version of every Property: its number, tag, time, note and how "
        "many few-shot examples and retrieval queries it has. A Property without a Prompt Set "
        "is listed with an `error`."
    ),
    responses={503: {"description": "Neo4j cannot be reached."}},
)
def list_prompt_sets(repository: Repository) -> dict[str, Any]:
    latest = {version.property: version for version in repository.list_latest()}
    prompt_sets = [
        _version_summary(latest[prop])
        if prop in latest
        else {"property": prop.value}
        | _NO_VERSION
        | {"examples": None, "retrieval_queries": None, "error": f"no Prompt Set for {prop.value}"}
        for prop in Property
    ]
    return {"prompt_sets": prompt_sets}


def _version_detail(version: PromptSetVersion) -> dict[str, Any]:
    return _version_metadata(version) | {
        "text": version.text,
        "prompt_set": version.prompt_set.model_dump(mode="json"),
    }


# The literal zip routes come before /prompt-sets/{prop}: {prop} is a Property, and would
# answer `download.zip` with 422.


@router.get(
    "/prompt-sets/download.zip",
    summary="Download every Prompt Set as a zip",
    description=(
        "A zip holding `<property>.yaml`, the stored text of the latest version, for every "
        "Property that has a Prompt Set; no manifest."
    ),
    response_class=Response,
    responses={
        200: {"content": {"application/zip": {}}},
        503: {"description": "Neo4j cannot be reached."},
    },
)
def download_prompt_sets_zip(repository: Repository) -> Response:
    return Response(
        content=write_zip(repository.list_latest()),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="prompt-sets.zip"'},
    )


async def _read_upload(file: UploadFile, limit: int) -> bytes:
    # One byte over the cap is enough to know the upload is too large.
    return await file.read(limit + 1)


def _too_large(exc: UploadTooLarge) -> HTTPException:
    return HTTPException(status_code=413, detail=str(exc))


@router.post(
    "/prompt-sets/upload.zip",
    summary="Upload Prompt Sets as a zip",
    description=(
        "Imports a zip of `<property>.yaml` files at its root, any subset of the Properties. "
        "Every entry is checked first; an unknown or repeated name, a file whose `property` is "
        "not its name, or an invalid Prompt Set rejects the whole zip and nothing is saved. "
        "Then all are saved in one transaction: each changed file becomes the next version of "
        "its Property, with the note; an unchanged one creates nothing (`created: false`). "
        "A `version` key in a file is ignored."
    ),
    response_description="`results`: per Property, in Property order, the version that is now "
    "the latest and whether it was created.",
    responses={
        400: {
            "description": "Not a zip, an empty zip, or bad entries: `detail` says why and "
            "`errors` lists every bad entry as `{file, error}`."
        },
        413: {"description": "The zip is over 5 MiB, packed or unpacked, or an entry over 1 MiB."},
        503: {"description": "Neo4j cannot be reached."},
    },
)
async def upload_prompt_sets_zip(
    repository: Repository,
    file: Annotated[UploadFile, File(description="The zip.")],
    note: Annotated[str | None, Form(description="Why; stored on every version created.")] = None,
) -> Any:
    try:
        texts = read_zip(await _read_upload(file, MAX_ZIP_BYTES))
    except UploadTooLarge as exc:
        raise _too_large(exc) from exc
    except ArchiveInvalid as exc:
        errors = [{"file": name, "error": error} for name, error in exc.errors.items()]
        return JSONResponse({"detail": str(exc), "errors": errors}, status_code=400)
    results = await run_in_threadpool(repository.save_many, texts, note=note or None)
    return {
        "results": [
            {
                "property": result.version.property.value,
                "number": result.version.number,
                "tag": result.version.tag,
                "created": result.created,
            }
            for result in results
        ]
    }


@router.get(
    "/prompt-sets/{prop}",
    summary="Read a Prompt Set",
    description=(
        "The latest Prompt Set Version of one Property, the live one: its YAML text as stored, "
        "its parsed content, and its number to send as `base_version` when saving."
    ),
    responses={
        404: {"description": "The Property has no Prompt Set."},
        503: {"description": "Neo4j cannot be reached."},
    },
)
def get_prompt_set(prop: Property, repository: Repository) -> dict[str, Any]:
    return _version_detail(repository.latest(prop))


@router.get(
    "/prompt-sets/{prop}/versions",
    summary="List a Prompt Set's versions",
    description="Every Prompt Set Version of one Property, newest first, without the text.",
    responses={503: {"description": "Neo4j cannot be reached."}},
)
def list_prompt_set_versions(prop: Property, repository: Repository) -> dict[str, Any]:
    versions = [_version_metadata(version) for version in repository.history(prop)]
    return {"property": prop.value, "versions": versions}


@router.get(
    "/prompt-sets/{prop}/versions/{number}",
    summary="Read a Prompt Set Version",
    description="One Prompt Set Version in full: its YAML text as stored and its parsed content.",
    responses={
        404: {"description": "The Property has no version with that number."},
        503: {"description": "Neo4j cannot be reached."},
    },
)
def get_prompt_set_version(prop: Property, number: int, repository: Repository) -> dict[str, Any]:
    return _version_detail(repository.get(prop, number))


def _saved(result: SaveResult) -> dict[str, Any]:
    previous = result.previous
    return _version_detail(result.version) | {
        "created": result.created,
        "previous_tag": previous.tag if previous else None,
    }


class PromptSetSave(BaseModel):
    # An unknown field, such as the retired `base_revision`, is refused (422), so an editor
    # built for the files fails loudly instead of saving without a check.
    model_config = ConfigDict(extra="forbid")

    text: str = Field(description="The whole YAML text, comments included, as it is to be stored.")
    base_version: int = Field(
        ge=0,
        description=(
            "The number of the version the editor loaded (0 when the Property had none); "
            "the save is refused if a newer version was saved since."
        ),
    )
    note: str | None = Field(default=None, description="Why the Prompt Set changed.")


@router.put(
    "/prompt-sets/{prop}",
    summary="Save a Prompt Set",
    description=(
        "Stores the given YAML text, kept as written, as the next Prompt Set Version of the "
        "Property; its number is given by the server. Text equal to the latest version creates "
        "nothing and answers that version with `created: false`. Refused when the text is not "
        "a valid Prompt Set for the Property, or when a version newer than `base_version` was "
        "saved since."
    ),
    response_description="The version saved, or the unchanged latest, with `created` and "
    "`previous_tag` (the latest version's tag before the save).",
    responses={
        400: {"description": "The text is not a valid Prompt Set for this Property."},
        409: {"description": "A newer version was saved since `base_version`."},
        503: {"description": "Neo4j cannot be reached."},
    },
)
def save_prompt_set(
    prop: Property, payload: PromptSetSave, repository: Repository
) -> dict[str, Any]:
    return _saved(
        repository.save(prop, payload.text, base_version=payload.base_version, note=payload.note)
    )


class PromptSetRestore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: str | None = Field(
        default=None, description="Why; without one, the note says which version was restored."
    )
    base_version: int | None = Field(
        default=None,
        ge=0,
        description="When given, the restore is refused if the latest version is not this one.",
    )


@router.post(
    "/prompt-sets/{prop}/versions/{number}/restore",
    summary="Restore a Prompt Set Version",
    description=(
        "Saves the text of an older Prompt Set Version as the next version, which makes it the "
        "live one again; no version is removed. When that text equals the latest version, "
        "nothing is created and the latest is answered with `created: false`. The body may be "
        "left out."
    ),
    response_description="As for saving: the version, `created` and `previous_tag`.",
    responses={
        404: {"description": "The Property has no version with that number."},
        409: {"description": "A version newer than `base_version` was saved since."},
        503: {"description": "Neo4j cannot be reached."},
    },
)
def restore_prompt_set_version(
    prop: Property,
    number: int,
    repository: Repository,
    payload: PromptSetRestore | None = None,
) -> dict[str, Any]:
    payload = payload or PromptSetRestore()
    restored = repository.get(prop, number)
    note = payload.note if payload.note is not None else f"restored from version {number}"
    return _saved(
        repository.save(prop, restored.text, base_version=payload.base_version, note=note)
    )


@router.get(
    "/prompt-sets/{prop}/download",
    summary="Download a Prompt Set",
    description=(
        "The YAML text of the latest Prompt Set Version, or of version `version`, byte for "
        "byte as stored, as the attachment `<property>.yaml`."
    ),
    response_class=Response,
    responses={
        200: {"content": {"text/yaml": {}}},
        404: {"description": "The Property has no Prompt Set, or no such version."},
        503: {"description": "Neo4j cannot be reached."},
    },
)
def download_prompt_set(
    prop: Property, repository: Repository, version: int | None = None
) -> Response:
    stored = repository.latest(prop) if version is None else repository.get(prop, version)
    return Response(
        content=stored.text.encode("utf-8"),
        media_type="text/yaml; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{file_name(prop)}"'},
    )


@router.post(
    "/prompt-sets/{prop}/upload",
    summary="Upload a Prompt Set",
    description=(
        "Saves an uploaded `<property>.yaml` (UTF-8; a byte order mark is dropped) as the next "
        "Prompt Set Version, as PUT /prompt-sets/{prop} does with its text. Its `property` must "
        "be this Property; a `version` key is ignored. It overwrites the latest version unless "
        "`base_version` is given. A file equal to the latest creates nothing."
    ),
    response_description="As for saving: the version, `created` and `previous_tag`.",
    responses={
        400: {"description": "Not UTF-8, or not a valid Prompt Set for this Property."},
        409: {"description": "A version newer than `base_version` was saved since."},
        413: {"description": "The file is over 1 MiB."},
        503: {"description": "Neo4j cannot be reached."},
    },
)
async def upload_prompt_set(
    prop: Property,
    repository: Repository,
    file: Annotated[UploadFile, File(description="The `<property>.yaml` file.")],
    note: Annotated[str | None, Form(description="Why the Prompt Set changed.")] = None,
    base_version: Annotated[
        int | None,
        Form(ge=0, description="When given, refused (409) unless the latest is this version."),
    ] = None,
) -> dict[str, Any]:
    try:
        text = decode_upload(await _read_upload(file, MAX_FILE_BYTES))
    except UploadTooLarge as exc:
        raise _too_large(exc) from exc
    result = await run_in_threadpool(
        repository.save, prop, text, base_version=base_version, note=note or None
    )
    return _saved(result)


# -- Analysis Runs ------------------------------------------------------------------------------


@router.post(
    "/analysis/runs",
    summary="Start an Analysis Run",
    description=(
        "Runs one Analysis Method over Documents x Properties in the background and stores the "
        "Property Findings in Neo4j. Findings already stored for the same Document, Property, "
        "method, Rendition, model, Prompt Set version and Model Parameters are reused unless "
        "`overwrite` is true. `temperature`, `top_p` and `reasoning_effort` default to the chat "
        "model's registry values when missing; an explicit null overrides to \"not sent\" (the "
        "field is left out of the request, so the provider's default applies). `max_tokens` "
        "defaults to the registry value when missing or null. "
        "Poll GET /analysis/status for progress."
    ),
    response_description="The planned run.",
    responses={
        400: {"description": "No Documents, or invalid Prompt Set."},
        404: {"description": "A Property has no Prompt Set."},
        409: {"description": "An Analysis Run or another job is running."},
        502: {
            "description": "Neo4j or the chat model could not be set up, or the retrieval "
            "method is not configured."
        },
        503: {"description": "Neo4j cannot be reached."},
    },
)
async def start_analysis_run(request: Request, payload: AnalysisRunRequest) -> dict[str, Any]:
    state = request.app.state
    return await state.operations.launch(KIND, state.workspace, start(payload))


@router.get(
    "/analysis/status",
    summary="Get Analysis Run status",
    description="Progress of the current or last Analysis Run.",
)
def analysis_status(request: Request) -> dict[str, Any]:
    return dict(request.app.state.operations.status(KIND))


@router.post(
    "/analysis/runs/cancel",
    summary="Cancel the running Analysis Run",
    description="Stops the run after the Finding it is working on; stored Findings are kept.",
    responses={409: {"description": "No Analysis Run is running."}},
)
def cancel_analysis_run(request: Request) -> dict[str, Any]:
    operations = request.app.state.operations
    operations.cancel(KIND)
    return {"status": "cancelling", "run_id": operations.status(KIND).get("run_id")}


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
    return {"runs": [run_payload(run, with_outcomes=False) for run in runs], "count": len(runs)}


@router.get(
    "/analysis/runs/{run_id}",
    summary="Get an Analysis Run",
    description="The run with the outcome of every Document x Property.",
    responses={404: {"description": "Unknown run."}},
)
def get_analysis_run(request: Request, run_id: str) -> dict[str, Any]:
    with _workspace(request) as workspace, upstream("Analysis store"):
        return run_payload(_require_run(workspace.analysis_store(), run_id))


@router.get(
    "/analysis/runs/{run_id}/findings",
    summary="Get a run's Property Findings",
    responses={404: {"description": "Unknown run."}},
)
def get_analysis_run_findings(request: Request, run_id: str) -> dict[str, Any]:
    with _workspace(request) as workspace, upstream("Analysis store"):
        run, findings = _run_with_findings(workspace.analysis_store(), run_id)
    return {
        "run": run_payload(run, with_outcomes=False),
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


@router.delete(
    "/analysis/runs/{run_id}",
    summary="Delete an Analysis Run",
    description=(
        "Removes the run and the Property Findings no other run includes; Findings another run "
        "still includes are kept."
    ),
    responses={
        404: {"description": "Unknown run."},
        409: {"description": "A Background Operation is running."},
        502: {"description": "Neo4j failed."},
    },
)
def delete_analysis_run(request: Request, run_id: str) -> dict[str, Any]:
    # The server's single-slot rule: a running operation may be about to reuse these Findings.
    busy = request.app.state.operations.busy()
    if busy:
        raise OperationBusy(f"{busy} is running")
    with _workspace(request) as workspace, upstream("Analysis store"):
        store = workspace.analysis_store()
        _require_run(store, run_id)
        removed = store.delete_run(run_id)
    return {"run_id": run_id, "findings_removed": removed}
