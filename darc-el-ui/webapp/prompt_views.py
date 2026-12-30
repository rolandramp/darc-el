"""Prompts page: the Prompt Set Versions of each Property, kept by the backend in Neo4j.

Each save makes the next version; the latest version is the live one. The backend refuses a
save when a newer version was saved since the editor loaded its version (base_version, 409),
and answers 503 while Neo4j cannot be reached.
"""

from __future__ import annotations

from typing import Any

import httpx
from django.contrib import messages
from django.http import Http404, HttpResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.views.decorators.http import require_POST

from webapp.analysis_views import (
    METHODS,
    PROPERTIES,
    RENDITIONS,
    _error_detail,
    _url,
    _with_time,
    chunk_version_choices,
)

PROPERTY_LABELS = dict(PROPERTIES)

NEO4J_UNREACHABLE = (
    "Neo4j is unreachable, and it holds the Prompt Sets: nothing can be read or saved until it "
    "is back."
)
TRIAL_TIMEOUT = 600.0
NEWER_VERSION = "A newer version exists; reload the page and try again."


class BackendAnswer:
    """What the backend answered: `status` None when it could not be reached at all."""

    def __init__(
        self,
        status: int | None,
        payload: Any = None,
        error: str | None = None,
        response: httpx.Response | None = None,
    ):
        self.status = status
        self.payload = payload
        self.error = error
        self.response = response

    def required_response(self) -> httpx.Response:
        """The backend's response; every answer without an `error` has one."""
        if self.response is None:
            raise ValueError(f"no response from the backend: {self.error}")
        return self.response

    @property
    def reason(self) -> str | None:
        """Why there is no answer, in the backend's own words where it gave any. `error` is for
        the Prompts page: of a 503 it says what Neo4j being away means there."""
        return self.error if self.response is None else _error_detail(self.response)


def _ask(
    method: str, endpoint: str, timeout: float = 20.0, expect_json: bool = True, **kwargs
) -> BackendAnswer:
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.request(method, _url(endpoint), **kwargs)
    except Exception as exc:
        return BackendAnswer(None, error=f"{method} {endpoint} failed: {exc}")
    status = response.status_code
    if status == 503:
        return BackendAnswer(status, error=NEO4J_UNREACHABLE, response=response)
    try:
        payload = response.json()
    except Exception:
        payload = None
    if not response.is_success:
        error = f"{method} {endpoint}: backend returned {status}: {_error_detail(response)}"
        return BackendAnswer(status, payload, error, response)
    if expect_json and payload is None:
        return BackendAnswer(status, error=f"{method} {endpoint}: backend did not return JSON")
    return BackendAnswer(status, payload, response=response)


def _context(**extra: Any) -> dict[str, Any]:
    return {"active_page": "prompts", **extra}


def _require_property(prop: str) -> str:
    if prop not in PROPERTY_LABELS:
        raise Http404(f"unknown Property {prop!r}")
    return PROPERTY_LABELS[prop]


def _choice(value: Any, choices: list[tuple[str, str]]) -> str:
    """`value` when it is one of the choices, else the first choice."""
    allowed = [key for key, _ in choices]
    return str(value) if str(value) in allowed else allowed[0]


def _base_version(value: Any) -> int:
    try:
        return max(int(str(value)), 0)
    except ValueError:
        return 0


def _list_context(**extra: Any) -> dict[str, Any]:
    answer = _ask("GET", "/prompt-sets")
    rows = [
        _with_time(row) | {"label": PROPERTY_LABELS.get(row["property"], row["property"])}
        for row in (answer.payload or {}).get("prompt_sets", [])
    ]
    return _context(prompt_sets=rows, list_error=answer.error, **extra)


def prompts_page(request):
    return render(request, "webapp/prompts.html", _list_context())


def _history(prop: str) -> dict[str, Any]:
    """The history table's context: every version, newest first, and the latest number."""
    answer = _ask("GET", f"/prompt-sets/{prop}/versions")
    versions = [_with_time(row) for row in (answer.payload or {}).get("versions", [])]
    return {
        "history": versions,
        "history_error": answer.error,
        "latest_number": versions[0]["number"] if versions else 0,
    }


def _page_context(request, prop: str, number: int | None = None) -> dict[str, Any]:
    """The Prompt Set page for the latest version, or read-only for version `number`."""
    context = _context(
        prop=prop, label=_require_property(prop), renditions=RENDITIONS, methods=METHODS
    )
    endpoint = (
        f"/prompt-sets/{prop}" if number is None else f"/prompt-sets/{prop}/versions/{number}"
    )
    answer = _ask("GET", endpoint)
    if number is None and answer.status == 404:
        # No version yet: the first save makes version 1.
        context.update(editing=True, text="", base_version=0, no_version=True)
    elif answer.error:
        context["load_error"] = answer.error
        return context
    else:
        shown = _with_time(answer.payload)
        context.update(
            version=shown,
            prompt_set=shown.get("prompt_set"),
            text=shown["text"],
            base_version=shown["number"],
            viewing_old=number is not None,
            editing=number is None and request.GET.get("edit") == "1",
        )
    context.update(_history(prop), chunk_versions=chunk_version_choices())
    return context


def prompt_set_page(request, prop: str):
    if request.method != "POST":
        return render(request, "webapp/prompt_set.html", _page_context(request, prop))

    _require_property(prop)
    text = str(request.POST.get("text", ""))
    base_version = _base_version(request.POST.get("base_version", "0"))
    note = str(request.POST.get("note", "")).strip()
    answer = _ask(
        "PUT",
        f"/prompt-sets/{prop}",
        json={"text": text, "base_version": base_version, "note": note or None},
    )
    if not answer.error:
        saved = answer.payload
        if saved.get("created"):
            messages.success(
                request,
                f"Saved {prop} as version {saved.get('number')}: "
                f"{saved.get('previous_tag') or '(none)'} → {saved.get('tag')}.",
            )
        else:
            messages.success(request, f"No change: {prop} is still {saved.get('tag')}.")
        return redirect("prompt_set", prop=prop)
    # Keep the edited text, the version it was based on and the note, so nothing is lost.
    context = _context(prop=prop, label=PROPERTY_LABELS[prop])
    context.update(
        editing=True,
        text=text,
        base_version=base_version,
        no_version=base_version == 0,
        note=note,
        save_error=answer.error,
        conflict=answer.status == 409,
        **_history(prop),
    )
    return render(request, "webapp/prompt_set.html", context)


def prompt_set_version_page(request, prop: str, number: int):
    context = _page_context(request, prop, number)
    return render(request, "webapp/prompt_set.html", context)


@require_POST
def prompt_set_restore(request, prop: str, number: int):
    _require_property(prop)
    body: dict[str, Any] = {"base_version": _base_version(request.POST.get("base_version", "0"))}
    note = str(request.POST.get("note", "")).strip()
    if note:
        body["note"] = note
    answer = _ask("POST", f"/prompt-sets/{prop}/versions/{number}/restore", json=body)
    if answer.status == 409:
        messages.error(request, f"Not restored: {NEWER_VERSION}")
    elif answer.error:
        messages.error(request, f"Not restored: {answer.error}")
    elif answer.payload.get("created"):
        messages.success(
            request,
            f"Restored version {number} as version {answer.payload.get('number')} "
            f"({answer.payload.get('tag')}).",
        )
    else:
        messages.success(
            request, f"No change: version {number} has the same text as the latest version."
        )
    return redirect("prompt_set", prop=prop)


def _file(sent: httpx.Response, content_type: str, disposition: str) -> HttpResponse:
    """The backend's file under the name it gave; `disposition` when it gave none."""
    response = HttpResponse(sent.content, content_type=content_type)
    response["Content-Disposition"] = sent.headers.get("content-disposition", disposition)
    return response


def _download(request, endpoint: str, back: str, **kwargs) -> HttpResponse:
    """The backend's file as it sent it, its file name kept; on an error, back to `back`."""
    answer = _ask("GET", endpoint, timeout=60.0, expect_json=False, **kwargs)
    if answer.error:
        messages.error(request, f"Not downloaded: {answer.error}")
        return redirect(back)
    sent = answer.required_response()
    return _file(sent, sent.headers.get("content-type", "application/octet-stream"), "attachment")


def _posted_file(request) -> dict[str, Any] | None:
    """The httpx `files` forwarding the posted file, None without one."""
    uploaded = request.FILES.get("file")
    if uploaded is None:
        return None
    return {"file": (uploaded.name, uploaded.read(), uploaded.content_type)}


def prompt_set_download(request, prop: str):
    """?version=N for an older version; the latest without."""
    _require_property(prop)
    version = str(request.GET.get("version", ""))
    params = {"version": int(version)} if version.isdigit() else {}
    return _download(
        request,
        f"/prompt-sets/{prop}/download",
        reverse("prompt_set", args=[prop]),
        params=params,
    )


@require_POST
def prompt_set_upload(request, prop: str):
    _require_property(prop)
    files = _posted_file(request)
    if files is None:
        messages.error(request, "No file chosen: nothing was uploaded.")
        return redirect("prompt_set", prop=prop)
    note = str(request.POST.get("note", "")).strip()
    answer = _ask(
        "POST",
        f"/prompt-sets/{prop}/upload",
        timeout=60.0,
        files=files,
        data={"note": note} if note else {},
    )
    if answer.error:
        messages.error(request, f"Not uploaded: {answer.error}")
    elif answer.payload.get("created"):
        messages.success(
            request,
            f"Uploaded {prop} as version {answer.payload.get('number')}: "
            f"{answer.payload.get('previous_tag') or '(none)'} → {answer.payload.get('tag')}.",
        )
    else:
        messages.success(
            request, f"No change: the file equals the latest version, {answer.payload.get('tag')}."
        )
    return redirect("prompt_set", prop=prop)


@require_POST
def prompt_set_trial(request, prop: str):
    """A Prompt Trial of the picked version (the latest when none is picked), shown on the
    Prompt Set page."""
    context = _page_context(request, prop)
    form = {
        "doi": str(request.POST.get("doi", "")).strip(),
        "version": str(request.POST.get("version", "")).strip(),
        "rendition": _choice(request.POST.get("rendition"), RENDITIONS),
        "method": _choice(request.POST.get("method"), METHODS),
        "chunking": str(request.POST.get("chunking", "")).strip(),
        "keyword_search": "keyword_search" in request.POST,
    }
    body: dict[str, Any] = {
        "doi": form["doi"],
        "property": prop,
        "rendition": form["rendition"],
        "method": form["method"],
    }
    if form["version"].isdigit():
        body["version"] = int(form["version"])
    if form["chunking"] and form["method"] == "retrieval":
        body["chunking"] = form["chunking"]
    if form["keyword_search"] and form["method"] == "retrieval":
        body["keyword_search"] = True
    # A Prompted trial asks the chat model once per page, which can take minutes.
    answer = _ask("POST", "/analysis/trial", timeout=TRIAL_TIMEOUT, json=body)
    context.update(trial_form=form, trial_result=answer.payload if not answer.error else None)
    context["trial_error"] = answer.error
    return render(request, "webapp/prompt_set.html", context)


def prompt_sets_zip(request):
    return _download(request, "/prompt-sets/download.zip", reverse("prompts"))


@require_POST
def prompt_sets_upload(request):
    """Shows, under the list as it is now, what the History Zip added or why it was refused."""
    files = _posted_file(request)
    if files is None:
        return render(request, "webapp/prompts.html", _list_context(upload_error="No file chosen."))
    answer = _ask("POST", "/prompt-sets/upload.zip", timeout=120.0, files=files)
    if answer.error:
        payload = answer.payload if isinstance(answer.payload, dict) else {}
        refused = answer.status in (400, 409, 413)
        extra = {
            "upload_error": (payload.get("detail") if refused else None) or answer.error,
            "upload_refused": refused,
            "upload_errors": payload.get("errors", []),
        }
    else:
        results = answer.payload.get("results", [])
        extra = {
            "upload_results": [
                row | {"label": PROPERTY_LABELS.get(row["property"], row["property"])}
                for row in results
            ]
        }
    return render(request, "webapp/prompts.html", _list_context(**extra))
