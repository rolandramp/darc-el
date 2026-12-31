"""Documents page: the Corpus as the backend sees it.

A Document is a PDF in the backend's data folder, named after its DOI. For each
Rendition (pypdf, OCR, OCR with figures) the page shows whether Text Extraction wrote it and whether
it is indexed, and lets the user upload PDFs, delete Documents and start Text
Extraction, reading figures or Indexing, one Document at a time or for every Document that needs it.
The page is about one Chunk version, the default or the one picked in ?chunking=: Indexing
starts with it, and the Indexing states and counts are its. Every Chunk set kept is listed too.
It also counts, per Rendition, the Documents extracted and indexed, and lists the
Documents not ready (failed Text Extraction, failed Indexing or Stale Chunks) with Delete.
A Document that is possibly incomplete (a one-page PDF) has a badge; ?show=incomplete lists only those.
Only one Background Operation runs at a time; the page reloads while one does.

The page also manages the Ground Truth: it lists the Documents that have one, also those without
a PDF, imports a file (.xlsx or .csv), downloads all of it as one, and deletes one Document's
Ground Truth or all of it.

Each DOI opens the page of that Document: its PDF beside the Ground Truth stored for it or the text
of one of its Renditions.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote, urlencode

import httpx
from django.contrib import messages
from django.http import Http404, HttpResponse
from django.shortcuts import redirect, render
from django.template.defaultfilters import pluralize
from django.urls import reverse
from django.views.decorators.clickjacking import xframe_options_sameorigin

from webapp.analysis_views import _call, _error_detail, _url, chunk_version_choices
from webapp.health import ServiceHealth, service_health
from webapp.model_parameters import OCR_OVERRIDES, override_fields, overrides
from webapp.prompt_views import _ask, _download, _file
from webapp.readiness import EXTRACTION_BADGES, INDEXING_BADGES, INDEXING_LABELS

RENDITIONS = [("pypdf", "pypdf"), ("ocr", "OCR"), ("ocr_figures", "OCR with figures")]
RENDITION_LABELS = dict(RENDITIONS)
# The Renditions whose Text Extraction calls the OCR model.
OCR_RENDITIONS = {"ocr", "ocr_figures"}

# Background Operations that keep each other out: while one runs, the page offers no new work.
OPERATIONS = [
    ("/extract/status", "Text Extraction"),
    ("/extract/figures/status", "Reading figures"),
    ("/renditions/index/status", "Indexing"),
    ("/pipeline/status", "A pipeline"),
    ("/analysis/status", "An Analysis Run"),
]

# Seconds between automatic reloads while one is running.
REFRESH_SECONDS = 5

# Seconds to wait when Ground Truth is imported, deleted or read for one Document: longer than the
# backend keeps trying to reach Neo4j, so that the page shows its answer.
GROUND_TRUTH_TIMEOUT = 60.0

# Indexing states that "Index all that need it" works on.
NEEDS_INDEXING = {"not_indexed", "failed", "stale"}
INDEX_ACTIONS = {"index", "index_pending"}
# Indexing states that keep a Document out of Analysis Runs until fixed.
NOT_READY_INDEXING = {"failed", "stale"}

# What the page of one Document says in place of a part that does not exist.
NO_PDF = "No PDF for this Document"


def _doi_path(doi: str) -> str:
    # `quote` leaves dots alone, and httpx would resolve a `..` segment to another route.
    return "/".join(
        segment.replace(".", "%2E") if segment in {".", ".."} else segment
        for segment in quote(doi, safe="/").split("/")
    )


# -- services the actions need -------------------------------------------


# The services the actions need, by Service Health row name.
NEEDED_SERVICES = {
    "OCR Server (llama.cpp)": "ocr",
    "Embedding Server (llama.cpp)": "embed",
    "Neo4j Knowledge Graph": "neo4j",
}


def _service_health() -> dict[str, ServiceHealth]:
    """Health of the services that Text Extraction (OCR) and Indexing need, as the backend reports it."""
    return {
        NEEDED_SERVICES[service.name]: service
        for service in service_health()
        if service.name in NEEDED_SERVICES
    }


def _unavailable(health: dict[str, ServiceHealth], key: str) -> str | None:
    service = health.get(key)
    if service is None or service.state == "up":
        return None
    return f"{service.name} is {service.state}: {service.detail}"


# -- actions ----------------------------------------------------------------


def _upload(request) -> None:
    files = request.FILES.getlist("files")
    if not files:
        messages.error(request, "Choose at least one PDF to upload.")
        return
    data: dict[str, Any] = {"extract": request.POST.getlist("extract")}
    doi = str(request.POST.get("doi", "")).strip()
    if doi:
        data["doi"] = doi
    multipart = [("files", (f.name, f.read(), f.content_type or "application/pdf")) for f in files]
    result, error = _call("POST", "/upload", timeout=120.0, files=multipart, data=data)
    if error:
        messages.error(request, error)
        return
    for item in result.get("files", []):
        if item.get("status") == "stored":
            messages.success(request, f"{item['file_name']}: stored as Document {item['doi']}.")
        else:
            messages.error(request, f"{item['file_name']}: {item.get('error')}")
    extraction = result.get("extraction") or {}
    if extraction.get("status") == "started":
        methods = ", ".join(RENDITION_LABELS.get(m, m) for m in extraction.get("methods", []))
        messages.success(request, f"Text Extraction ({methods}) started.")
    elif extraction.get("status") == "not_started":
        messages.error(request, f"Text Extraction not started: {extraction.get('reason')}")


def delete_document(request) -> None:
    doi = str(request.POST.get("doi", "")).strip()
    if not doi:
        messages.error(request, "No Document given.")
        return
    result, error = _call("DELETE", f"/documents/{_doi_path(doi)}")
    if error:
        messages.error(request, error)
        return
    message = (
        f"Deleted {doi}: PDF, {len(result.get('renditions_removed') or [])} Rendition(s) and "
        f"{result.get('chunks_removed', 0)} Chunks. Its Property Findings are kept."
    )
    messages.success(request, message)
    if result.get("chunk_error"):
        messages.error(request, f"Chunks could not be removed: {result['chunk_error']}")


def _import_ground_truth(request) -> None:
    upload = request.FILES.get("ground_truth")
    if upload is None:
        messages.error(request, "Choose a Ground Truth file (.xlsx or .csv) to import.")
        return
    content_type = upload.content_type or "application/octet-stream"
    result, error = _call(
        "POST",
        "/ground-truth/import",
        timeout=GROUND_TRUTH_TIMEOUT,
        files={"file": (upload.name, upload.read(), content_type)},
        data={"replace": "true" if request.POST.get("replace") else "false"},
    )
    if error:
        messages.error(request, f"Ground Truth not imported: {error}")
        return
    added = len(result["added"])
    messages.success(
        request,
        f"{upload.name} imported: {added} Document{pluralize(added)} added, "
        f"{len(result['skipped'])} skipped (stored with the same values), "
        f"{len(result['replaced'])} replaced.",
    )
    if conflicts := result["conflicts"]:
        named = "; ".join(
            f"{c['doi']} (from {c['source_file']}, imported {c['imported_at'][:19]})"
            for c in conflicts
        )
        messages.warning(
            request,
            f"{len(conflicts)} Document{pluralize(len(conflicts))} not imported, because other "
            f"values are stored: {named}. The stored values stay. To replace them, import the "
            'file again with "Replace conflicting Documents" ticked.',
        )
    if result["orphan_rows"]:
        rows = ", ".join(map(str, result["orphan_rows"]))
        messages.warning(request, f"Rows above the first DOI were left out: {rows}.")
    if cells := result["unparsed_cell_count"]:
        messages.warning(
            request,
            f"{cells} cell{pluralize(cells)} {pluralize(cells, 'is not a number,are not numbers')}"
            ": reported, but without a value to compare.",
        )


def _delete_ground_truth(request) -> None:
    doi = str(request.POST.get("doi", "")).strip()
    if not doi:
        messages.error(request, "No Document given.")
        return
    _, error = _call("DELETE", f"/ground-truth/{_doi_path(doi)}", timeout=GROUND_TRUTH_TIMEOUT)
    if error:
        messages.error(request, error)
    else:
        messages.success(request, f"Ground Truth of {doi} deleted. Its Property Findings are kept.")


def _delete_all_ground_truth(request) -> None:
    result, error = _call("DELETE", "/ground-truth", timeout=GROUND_TRUTH_TIMEOUT)
    if error:
        messages.error(request, error)
    else:
        removed = result["removed"]
        messages.success(
            request,
            f"Ground Truth of {removed} Document{pluralize(removed)} deleted. "
            "Property Findings are kept.",
        )


GROUND_TRUTH_ACTIONS = {
    "ground_truth_import": _import_ground_truth,
    "ground_truth_delete": _delete_ground_truth,
    "ground_truth_delete_all": _delete_all_ground_truth,
}


def ground_truth_file(request):
    """?format=csv|xlsx: the whole Ground Truth as a file that can be imported again."""
    params = {"format": str(request.GET.get("format", ""))}
    return _download(request, "/ground-truth/file", reverse("documents"), params=params)


def ocr_parameters() -> dict[str, Any]:
    """The Model parameters inputs of Text Extraction, prefilled from the default OCR model,
    which is the one OCR uses. Read from GET /llm/registry, which calls no Provider."""
    data, error = _call("GET", "/llm/registry")
    registry = (data or {}).get("registry", {})
    model = registry.get("default_ocr_model")
    parameters = (registry.get("models", {}).get(model) or {}).get("parameters")
    if not error and not model:
        error = "the registry names no default OCR model"
    return {"model": model, "error": error, "fields": override_fields(parameters, OCR_OVERRIDES)}


def _start_extraction(
    request, dois: list[str], rendition: str, overwrite: bool, parameters: dict[str, Any]
) -> None:
    payload = {"dois": dois, "methods": [rendition], "overwrite": overwrite, **parameters}
    _, error = _call("POST", "/extract/batch", json=payload)
    if error:
        messages.error(request, error)
    else:
        messages.success(
            request,
            f"Text Extraction ({RENDITION_LABELS[rendition]}) started for {len(dois)} Document(s).",
        )


def _start_figures(request, dois: list[str]) -> None:
    _, error = _call("POST", "/extract/figures", json={"dois": dois})
    if error:
        messages.error(request, error)
    else:
        messages.success(request, f"Reading figures started for {len(dois)} Document(s).")


def _cancel_figures(request) -> None:
    _, error = _call("POST", "/extract/figures/cancel")
    if error:
        messages.error(request, error)
    else:
        messages.success(
            request, "Reading figures stops after the current figure; finished Documents are kept."
        )


def _needs_figures(document: dict[str, Any]) -> bool:
    """Whether "Read figures" would do something: it has an OCR Rendition, and its OCR with
    figures is missing, has images that failed or is from an earlier OCR."""
    if document["renditions"]["ocr"]["extraction"]["state"] != "exists":
        return False
    extraction = document["renditions"]["ocr_figures"]["extraction"]
    return (
        extraction["state"] != "exists"
        or bool((extraction.get("figures") or {}).get("failed"))
        or extraction.get("from_earlier_ocr") is True
    )


def _start_pending_figures(request) -> None:
    listing, error = _call("GET", "/documents")
    dois = [d["doi"] for d in (listing or {}).get("documents", []) if _needs_figures(d)]
    if error:
        messages.error(request, error)
    elif not dois:
        messages.success(request, "The figures of every OCR Rendition are read.")
    else:
        _start_figures(request, dois)


def _start_indexing(
    request, dois: list[str], rendition: str, overwrite: bool, chunking: str
) -> None:
    payload = {"rendition": rendition, "dois": dois, "overwrite": overwrite}
    if chunking:
        payload["chunking"] = chunking
    _, error = _call("POST", "/renditions/index", json=payload)
    if error:
        messages.error(request, error)
    else:
        messages.success(
            request,
            f"Indexing of the {RENDITION_LABELS[rendition]} Rendition started for "
            f"{len(dois)} Document(s){f', Chunk version {chunking}' if chunking else ''}.",
        )


# -- Chunk versions ---------------------------------------------------------


def _of_chunk_version(
    documents: list[dict[str, Any]], versions: dict[str, Any], chunking: str
) -> list[dict[str, Any]]:
    """The Documents of GET /documents with each Rendition's `indexing` the state of the Chunk
    version `chunking` ("" for the default), and in `chunk_sets` every Chunk set it has."""
    set_ids = {version["name"]: version["chunk_set"] for version in versions["options"]}
    default = set_ids.get(versions["default"])
    chosen = set_ids.get(chunking) if chunking else default

    def rendition(status: dict[str, Any]) -> dict[str, Any]:
        indexing, others = status["indexing"], status.get("other_chunk_sets") or []
        own = {
            **indexing,
            "chunk_version": versions["default"] or "default",
            "embedding_model": versions["embedding_model"],
        }
        kept = indexing["state"] != "unknown" and (
            indexing["state"] != "not_indexed" or indexing.get("chunk_count")
        )
        if indexing["state"] == "unknown" or (chosen is None and chunking):
            shown = {"state": "unknown"}
        elif chosen == default:
            shown = indexing
        else:
            shown = next(
                (other for other in others if other["chunk_set"] == chosen),
                {"state": "not_indexed"},
            )
        return {
            **status,
            "indexing": shown,
            "chunk_sets": [
                {
                    **chunk_set,
                    "label": INDEXING_LABELS.get(chunk_set["state"], chunk_set["state"]),
                    "other_model": chunk_set["embedding_model"] != versions["embedding_model"],
                }
                for chunk_set in ([own] if kept else []) + others
            ],
        }

    return [
        {**document, "renditions": {k: rendition(s) for k, s in document["renditions"].items()}}
        for document in documents
    ]


def _pending(
    rendition: str, step: str, versions: dict[str, Any], chunking: str
) -> tuple[list[str], str | None]:
    """DOIs whose Rendition still needs Text Extraction, or Indexing with the Chunk version, or
    an error message."""
    if step == "index" and chunking and versions["error"]:
        return [], versions["error"]  # its Chunk sets can't be told
    listing, error = _call("GET", "/documents")
    if error:
        return [], error
    dois = []
    for document in _of_chunk_version(listing.get("documents", []), versions, chunking):
        status = document["renditions"][rendition]
        if step == "extract" and status["extraction"]["state"] != "exists":
            dois.append(document["doi"])
        elif (
            step == "index"
            and status["extraction"]["state"] == "exists"
            and status["indexing"]["state"] in NEEDS_INDEXING
        ):
            dois.append(document["doi"])
    return dois, None


def _handle_post(request, versions: dict[str, Any], chunking: str) -> None:
    action = str(request.POST.get("action", "")).strip()
    rendition = str(request.POST.get("rendition", "")).strip()
    if action in {"extract", "index", "extract_pending", "index_pending"} and (
        rendition not in RENDITION_LABELS
    ):
        messages.error(request, f"Unknown Rendition {rendition!r}.")
        return
    overwrite = request.POST.get("overwrite") == "1"
    doi = str(request.POST.get("doi", "")).strip()
    # The OCR Model Parameters the user changed; pypdf has none.
    parameters: dict[str, Any] = {}
    if action in {"extract", "extract_pending"} and rendition in OCR_RENDITIONS:
        try:
            parameters = overrides(request.POST, OCR_OVERRIDES)
        except ValueError as exc:
            messages.error(request, f"Text Extraction not started: {exc}")
            return

    if action in GROUND_TRUTH_ACTIONS:
        GROUND_TRUTH_ACTIONS[action](request)
    elif action == "upload":
        _upload(request)
    elif action == "delete":
        delete_document(request)
    elif action == "figures":
        _start_figures(request, [doi])
    elif action == "figures_pending":
        _start_pending_figures(request)
    elif action == "cancel_figures":
        _cancel_figures(request)
    elif action == "extract":
        _start_extraction(request, [doi], rendition, overwrite, parameters)
    elif action == "index":
        _start_indexing(request, [doi], rendition, overwrite, chunking)
    elif action in {"extract_pending", "index_pending"}:
        step = action.removesuffix("_pending")
        dois, error = _pending(rendition, step, versions, chunking)
        if error:
            messages.error(request, error)
        elif not dois:
            messages.success(request, f"No Document needs this for {RENDITION_LABELS[rendition]}.")
        elif step == "extract":
            # Missing or failed: nothing to overwrite.
            _start_extraction(request, dois, rendition, overwrite=False, parameters=parameters)
        else:
            # Stale and failed ones still hold Chunks, which only overwrite replaces.
            _start_indexing(request, dois, rendition, overwrite=True, chunking=chunking)
    else:
        messages.error(request, f"Unknown action {action!r}.")


# -- page -------------------------------------------------------------------


def _readiness(
    documents: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per Rendition, how many Documents are extracted and indexed; and every Document not ready.

    The same as the backend's GET /corpus readiness and problems, taken from the listing the page
    already has. A Rendition never extracted is not a problem; a failed or Stale one is.
    """
    counts: dict[str, dict[str, Any]] = {
        key: {"label": label, "extracted": 0, "indexed": 0} for key, label in RENDITIONS
    }
    problems = []
    for document in documents:
        for key, label in RENDITIONS:
            extraction = document["renditions"][key]["extraction"]
            indexing = document["renditions"][key]["indexing"]
            if extraction["state"] == "exists":
                counts[key]["extracted"] += 1
            elif extraction["state"] == "failed":
                problems.append(_problem(document["doi"], label, "extraction", extraction))
                continue
            if indexing["state"] == "indexed":
                counts[key]["indexed"] += 1
            elif indexing["state"] in NOT_READY_INDEXING:
                problems.append(_problem(document["doi"], label, "indexing", indexing))
    return list(counts.values()), problems


def _problem(doi: str, rendition: str, stage: str, stage_status: dict[str, Any]) -> dict[str, Any]:
    return {
        "doi": doi,
        "rendition": rendition,
        "stage": stage,
        "state": stage_status["state"],
        "error": stage_status.get("error"),
    }


def _cells(
    document: dict[str, Any], busy: str | None, health: dict[str, ServiceHealth]
) -> list[dict[str, Any]]:
    """One table cell per Rendition: its states and which actions are open, and why not."""
    cells = []
    for key, label in RENDITIONS:
        status = document["renditions"][key]
        extraction = status["extraction"]
        indexing = status["indexing"]
        extract_blocked = busy and f"{busy} is running"
        if not extract_blocked and key in OCR_RENDITIONS:
            extract_blocked = _unavailable(health, "ocr")
        index_blocked = busy and f"{busy} is running"
        if not index_blocked and extraction["state"] != "exists":
            index_blocked = "Extract this Rendition first"
        if not index_blocked:
            index_blocked = _unavailable(health, "embed") or _unavailable(health, "neo4j")
        cells.append(
            {
                "key": key,
                "label": label,
                "extraction": extraction,
                "extraction_badge": EXTRACTION_BADGES.get(extraction["state"], "status-warn"),
                "indexing": indexing,
                "chunk_sets": status["chunk_sets"],
                "indexing_badge": INDEXING_BADGES.get(indexing["state"], "status-warn"),
                "indexing_label": INDEXING_LABELS.get(indexing["state"], indexing["state"]),
                "extract_blocked": extract_blocked or None,
                "index_blocked": index_blocked or None,
                "reextract": extraction["state"] == "exists",
                "needs_figures": key == "ocr_figures" and _needs_figures(document),
                "reindex": indexing["state"] in {"indexed", "stale"}
                or (indexing["state"] == "failed" and indexing.get("chunk_count")),
            }
        )
    return cells


def _page_query(chunking: str, incomplete_only: bool) -> str:
    """The page's query string for the picked Chunk version and filter, "" for the defaults."""
    query = {}
    if chunking:
        query["chunking"] = chunking
    if incomplete_only:
        query["show"] = "incomplete"
    return f"?{urlencode(query)}" if query else ""


def document_page(request):
    versions = chunk_version_choices()
    # The page's forms post to its own URL, so the picked version and filter stay in the query.
    incomplete_only = request.GET.get("show") == "incomplete"
    chunking = str(request.GET.get("chunking", "")).strip()
    names = [version["name"] for version in versions["options"]]
    unknown = chunking and not versions["error"] and chunking not in names
    if unknown and (request.method != "POST" or request.POST.get("action") in INDEX_ACTIONS):
        messages.error(
            request, f"No Chunk version {chunking!r}; there are: {', '.join(names)}. Pick one."
        )
        return redirect("documents")
    if chunking == versions["default"]:
        chunking = ""
    if request.method == "POST":
        _handle_post(request, versions, chunking)
        # Redirect, so the automatic reload does not post the form again.
        return redirect(reverse("documents") + _page_query(chunking, incomplete_only))

    listing, documents_error = _call("GET", "/documents")
    ground_truth, ground_truth_error = _call("GET", "/ground-truth")
    if ground_truth and not documents_error:
        with_pdf = {document["doi"] for document in listing["documents"]}
        for document in ground_truth["documents"]:
            document["no_pdf"] = document["doi"] not in with_pdf
    statuses = {}
    for endpoint, name in OPERATIONS:
        status, _ = _call("GET", endpoint)
        statuses[name] = status or {}
    busy = next(
        (name for name, status in statuses.items() if status.get("state") == "running"), None
    )
    health = _service_health()

    documents = _of_chunk_version((listing or {}).get("documents", []), versions, chunking)
    rows: list[dict[str, Any]] = [
        {**document, "cells": _cells(document, busy, health)} for document in documents
    ]
    incomplete = [row for row in rows if row.get("possibly_incomplete")]
    readiness, not_ready = _readiness(documents)
    pending = []
    for key, label in RENDITIONS:
        to_extract = sum(
            1 for row in rows if row["renditions"][key]["extraction"]["state"] != "exists"
        )
        to_index = sum(
            1
            for row in rows
            if row["renditions"][key]["extraction"]["state"] == "exists"
            and row["renditions"][key]["indexing"]["state"] in NEEDS_INDEXING
        )
        extract_blocked = busy and f"{busy} is running"
        if not extract_blocked and key in OCR_RENDITIONS:
            extract_blocked = _unavailable(health, "ocr")
        index_blocked = (
            (busy and f"{busy} is running")
            or _unavailable(health, "embed")
            or (_unavailable(health, "neo4j"))
        )
        pending.append(
            {
                "key": key,
                "label": label,
                "to_extract": to_extract,
                "to_index": to_index,
                "extract_blocked": extract_blocked or None,
                "index_blocked": index_blocked or None,
            }
        )

    to_read_figures = [document for document in documents if _needs_figures(document)]
    context = {
        "active_page": "documents",
        "renditions": RENDITIONS,
        "chunk_versions": versions,
        "chunking": chunking,
        "rows": rows,
        "shown_rows": incomplete if incomplete_only else rows,
        "incomplete_count": len(incomplete),
        "incomplete_only": incomplete_only,
        "all_url": _page_query(chunking, False) or reverse("documents"),
        "incomplete_url": _page_query(chunking, True),
        "pending": pending,
        "readiness": readiness,
        "not_ready": not_ready,
        "documents_error": documents_error,
        "ground_truth": ground_truth,
        "ground_truth_error": ground_truth_error,
        "index_error": (listing or {}).get("index_error"),
        "extraction_status": statuses["Text Extraction"],
        "index_status": statuses["Indexing"],
        "figures_status": statuses["Reading figures"],
        "to_read_figures": len(to_read_figures),
        # Those whose OCR with figures is there already, so that it changes.
        "to_change_figures": sum(
            document["renditions"]["ocr_figures"]["extraction"]["state"] == "exists"
            for document in to_read_figures
        ),
        "figures_blocked": (busy and f"{busy} is running") or _unavailable(health, "ocr"),
        "busy": busy,
        "ocr_unavailable": _unavailable(health, "ocr"),
        "ocr_parameters": ocr_parameters(),
        "refresh_seconds": REFRESH_SECONDS if busy else None,
    }
    return render(request, "webapp/documents.html", context)


def rendition_page(request, rendition: str, doi: str):
    context = {
        "active_page": "documents",
        "doi": doi,
        "rendition_label": RENDITION_LABELS.get(rendition, rendition),
        "markdown": None,
        "error": None,
    }
    endpoint = f"/documents/{_doi_path(doi)}/renditions/{quote(rendition, safe='')}"
    try:
        with httpx.Client(timeout=20.0) as client:
            response = client.request("GET", _url(endpoint))
    except Exception as exc:
        context["error"] = f"GET {endpoint} failed: {exc}"
    else:
        if response.is_success:
            context["markdown"] = response.text
        else:
            context["error"] = (
                f"GET {endpoint}: backend returned {response.status_code}: {_error_detail(response)}"
            )
    return render(request, "webapp/rendition.html", context)


# -- one Document beside its Ground Truth or a Rendition -----------------------


def document_view_page(request, doi: str):
    """?page=N opens the PDF at that page of the file. The PDF, the Ground Truth and
    the Renditions load by themselves, so the page asks the backend for nothing and each shows
    without the others."""
    page = re.fullmatch("0*([1-9][0-9]*)", request.GET.get("page", ""))
    context = {
        "active_page": "documents",
        "doi": doi,
        "page": page[1] if page else None,
        "renditions": RENDITIONS,
    }
    return render(request, "webapp/document_view.html", context)


@xframe_options_sameorigin
def document_pdf(request, doi: str):
    """The PDF for the page's frame. An error is text to read in the frame, not a redirect."""
    answer = _ask("GET", f"/documents/{_doi_path(doi)}/pdf", timeout=60.0, expect_json=False)
    if answer.error:
        missing = answer.status == 404
        text = NO_PDF if missing else f"The PDF could not be loaded: {answer.reason}"
        return HttpResponse(
            text, status=answer.status or 502, content_type="text/plain; charset=utf-8"
        )
    pdf = _file(answer.required_response(), "application/pdf", "inline")
    # Without it a browser may show the PDF of a replaced Document.
    pdf["Cache-Control"] = "no-cache"
    return pdf


# The columns after Material: the Property, its Quantity and the heading. Economic Viability has no
# Quantity: it is recorded as text.
GROUND_TRUTH_COLUMNS = [
    ("overpotential", "overpotential_mV", "Overpotential (mV)"),
    ("activation_energy", "activation_energy_kJ_mol", "Activation Energy (kJ/mol)"),
    ("stability", "duration_h", "Stability (h)"),
    ("stability", "cycles", "Stability (cycles)"),
    ("stability", "performance_loss_pct", "Performance loss (%)"),
    ("stability", "catalyst_loss_pct", "Catalyst loss (%)"),
    ("economic_viability", None, "Economic Viability"),
]


def _value_cell(row: dict[str, Any], quantity: str | None) -> dict[str, Any]:
    """What a material row says in a column of an assessed Property; "-" is "not reported"."""
    if quantity is None:
        return {"text": row["economic_viability"] or "-"}
    if quantity in row["unparsed"]:
        return {"text": row["unparsed"][quantity], "unparsed": True}
    value = row["values"].get(quantity)
    if value is None:
        return {"text": "-"}
    # As text, since a template would round it: 310.0 as "310".
    return {"text": str(int(value) if value == int(value) else value)}


def ground_truth_values(request, doi: str):
    """The stored values, for the page's script. Always a 200: the script replaces any other answer
    with a message of its own."""
    answer = _ask("GET", f"/ground-truth/{_doi_path(doi)}", timeout=GROUND_TRUTH_TIMEOUT)
    context: dict[str, Any] = {}
    if answer.error:
        if answer.status != 404:
            context["error"] = f"The Ground Truth could not be loaded: {answer.reason}"
    else:
        ground_truth = answer.payload
        assessed = ground_truth["covered_properties"]
        context = {
            "ground_truth": ground_truth,
            "columns": [
                {"heading": heading, "assessed": prop in assessed}
                for prop, _, heading in GROUND_TRUTH_COLUMNS
            ],
            "rows": [
                {
                    "material": row["material"],
                    "cells": [
                        _value_cell(row, quantity) if prop in assessed else {"text": ""}
                        for prop, quantity, _ in GROUND_TRUTH_COLUMNS
                    ],
                }
                for row in ground_truth["materials"]
            ],
        }
    return render(request, "webapp/_ground_truth_values.html", context)


# As the backend finds the pages of a Rendition (`corpus/renditions.py`), but without the white
# space after the heading: a mark that ends inside a "\r\n" would show it as two line breaks.
PAGE_HEADING = re.compile(r"^## Page (\d+)(?=\s*$)", re.MULTILINE)


def _page_parts(markdown: str) -> list[dict[str, str]]:
    """The whole text in parts, for the template to mark: each page's heading, with its number, and
    what is between them."""
    parts = []
    end = 0
    for heading in PAGE_HEADING.finditer(markdown):
        parts.append({"text": markdown[end : heading.start()]})
        parts.append({"text": heading[0], "page": heading[1].lstrip("0")})
        end = heading.end()
    return [*parts, {"text": markdown[end:]}]


def document_text(request, rendition: str, doi: str):
    """One Rendition as stored, but with its NULs visible, for the page's script. A 200 also when it
    is missing or the backend fails: the answer says so."""
    if rendition not in RENDITION_LABELS:
        raise Http404(f"unknown Rendition {rendition!r}")
    answer = _ask("GET", f"/documents/{_doi_path(doi)}/renditions/{rendition}", expect_json=False)
    context = {"label": RENDITION_LABELS[rendition]}
    if not answer.error:
        # A browser drops a NUL, and pypdf can give one for a sign, such as the minus of "-167".
        markdown = answer.required_response().text
        context["parts"] = _page_parts(markdown.replace("\0", "\u2400"))
    elif answer.status != 404:
        context["error"] = f"The text could not be loaded: {answer.reason}"
    return render(request, "webapp/_rendition_text.html", context)
