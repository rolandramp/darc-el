"""HTTP routes of Analysis: Prompt Trials, and listing, reading and saving the Prompt Sets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, Request
from infra.errors import NotFound, upstream
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from vocabulary import Property

from .prompt_sets import (
    PromptSetFile,
    read_prompt_set_file,
    resolve_prompts_dir,
    save_prompt_set_file,
)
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
