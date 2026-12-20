"""HTTP routes of Analysis: Prompt Trials, listing, reading and saving the Prompt Sets, and
Analysis Runs (start, status, cancel, list, read, delete, and their Findings as JSON and CSV)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, Request, Response
from infra.background_operations import OperationBusy
from infra.errors import NotFound, upstream
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from vocabulary import Property

from .export import findings_to_csv
from .models import AnalysisRun, AnalysisRunRequest
from .operation import KIND, run_payload, start
from .prompt_sets import (
    PromptSetFile,
    read_prompt_set_file,
    resolve_prompts_dir,
    save_prompt_set_file,
)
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
        "It uses the latest version of the Property's Prompt Set; use it to tailor them."
    ),
    response_description="Finding, expected Ground Truth values and per-page answers.",
    responses={
        400: {"description": "Invalid Prompt Set."},
        404: {"description": "No Markdown Rendition of that kind, or no Prompt Set."},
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
        # Transitional: the file's ignored `version` key, until the routes read the repository.
        "version": prompt_set._file_version if prompt_set else None,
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
