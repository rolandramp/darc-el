"""Analysis page: start the pipeline for a Run Scope (the Ground Truth Documents, the whole
Corpus or Selected Documents), follow its progress, browse and delete Analysis Runs and their
Property Findings, benchmark runs against the Ground Truth, and export the Property Findings
and the Reporting Matrix of runs as CSV.

All data comes from the backend API; the UI keeps no state of its own. CSV downloads
are proxied, because the browser cannot reach the backend's compose host name.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any
from urllib.parse import quote

import httpx
from django.conf import settings
from django.contrib import messages
from django.http import HttpResponse
from django.shortcuts import redirect, render

from webapp.model_parameters import (
    CHAT_NOT_SENT,
    CHAT_OVERRIDES,
    input_values,
    override_fields,
    overrides,
)
from webapp.readiness import rendition_badges

PROPERTIES = [
    ("overpotential", "Overpotential"),
    ("activation_energy", "Activation Energy"),
    ("stability", "Stability"),
    ("economic_viability", "Economic Viability"),
]
METHODS = [("prompted", "Prompted (few-shot, page by page)"), ("retrieval", "Retrieval (RAG)")]
RENDITIONS = [("ocr", "OCR"), ("ocr_figures", "OCR with figures"), ("pypdf", "pypdf")]
# The Run Scopes the start form offers; "custom" sends the picked DOIs instead of a scope.
SCOPES = {"ground_truth", "corpus"}

# What the start form offers to do with stored Findings: value, label. The first is the default.
FINDING_CHOICES = [
    ("reuse", "Reuse stored Findings"),
    ("ask_again", "Ask again and keep the old answers"),
    ("overwrite", "Ask again and replace the old answers"),
]
# How many failed Findings the run page lists.
FAILED_SHOWN = 20

# The runs table's scope filter: ?scope= value -> label. "all" shows every run.
SCOPE_FILTERS = [
    ("all", "All"),
    ("ground_truth", "Ground Truth"),
    ("corpus", "Whole Corpus"),
    ("custom", "Selected Documents"),
]

# Export format -> (backend POST /corpus/export format, download file name).
EXPORT_FORMATS = {
    "findings": ("findings.csv", "findings.csv"),
    "matrix": ("matrix.csv", "reporting_matrix.csv"),
}

NO_RUNS_SELECTED = "No Analysis Runs selected."
# POST /benchmark's 400 detail when the runs share no Document with the Ground Truth: a notice.
NO_GROUND_TRUTH = "No Ground Truth Documents in scope"

# Seconds between automatic reloads while a pipeline or Analysis Run is running.
REFRESH_SECONDS = 5


def _url(endpoint: str) -> str:
    return f"{settings.BACKEND_BASE_URL}{endpoint}"


def _error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except Exception:
        return response.text or response.reason_phrase
    if isinstance(payload, dict) and "detail" in payload:
        return str(payload["detail"])
    return json.dumps(payload)


def _call(method: str, endpoint: str, timeout: float = 20.0, **kwargs) -> tuple[Any, str | None]:
    """(JSON payload, None) on success, (None, error message) otherwise."""
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.request(method, _url(endpoint), **kwargs)
    except Exception as exc:
        return None, f"{method} {endpoint} failed: {exc}"
    if not response.is_success:
        return (
            None,
            f"{method} {endpoint}: backend returned {response.status_code}: {_error_detail(response)}",
        )
    try:
        return response.json(), None
    except Exception:
        return None, f"{method} {endpoint}: backend did not return JSON"


def chat_model_choices() -> dict[str, Any]:
    """The registered chat models to pick from (role chat or none), for the pipeline forms.

    Read from GET /llm/registry, which calls no Provider, so the pages can keep reloading
    while work runs. A model whose Provider needs a key it does not have is offered disabled.
    """
    data, error = _call("GET", "/llm/registry")
    if error or not data:
        return {
            "options": [],
            "default": None,
            "error": error or "no registry",
            "parameters": {"": input_values(None, CHAT_OVERRIDES, CHAT_NOT_SENT)},
            "fields": override_fields(None, CHAT_OVERRIDES, CHAT_NOT_SENT),
        }
    registry = data.get("registry", {})
    providers = registry.get("providers", {})
    keys = data.get("keys", {})
    models = registry.get("models", {})
    default = registry.get("default_model")
    options = []
    for name, model in models.items():
        if model.get("role") not in (None, "", "chat"):
            continue
        provider = model.get("provider", "")
        needs_key = bool(providers.get(provider, {}).get("requires_key"))
        missing = needs_key and keys.get(provider, {}).get("source", "none") == "none"
        options.append({"name": name, "provider": provider, "disabled": missing})
    # Each option's values to prefill, "" being the default model; the page's script switches
    # the inputs to them when another model is picked.
    default_parameters = (models.get(default) or {}).get("parameters")
    parameters = {"": input_values(default_parameters, CHAT_OVERRIDES, CHAT_NOT_SENT)}
    for option in options:
        parameters[option["name"]] = input_values(
            models[option["name"]].get("parameters"), CHAT_OVERRIDES, CHAT_NOT_SENT
        )
    return {
        "options": options,
        "default": default,
        "error": None,
        "parameters": parameters,
        "fields": override_fields(default_parameters, CHAT_OVERRIDES, CHAT_NOT_SENT),
    }


def chunk_version_choices() -> dict[str, Any]:
    """The Chunk versions to pick from, for Indexing and the Retrieval Method, from
    GET /chunk-versions. Without them only the default is offered, and `error` says why."""
    data, error = _call("GET", "/chunk-versions")
    data = data or {}
    return {
        "options": data.get("versions", []),
        "default": data.get("default"),
        "embedding_model": data.get("embedding_model"),
        "error": error,
    }


def _with_time(row: dict[str, Any]) -> dict[str, Any]:
    """The row with `saved_at`, its created_at as a datetime for the templates."""
    try:
        saved_at = datetime.fromisoformat(str(row.get("created_at")))
    except ValueError:
        saved_at = None
    return row | {"saved_at": saved_at}


def prompt_set_version_choices() -> list[dict[str, Any]]:
    """Per Property, the Prompt Set Versions to pick from, newest first, from
    GET /prompt-sets/{prop}/versions. Without them only the latest is offered, and `error` says
    why."""
    with ThreadPoolExecutor(max_workers=len(PROPERTIES)) as pool:
        answers = pool.map(
            lambda prop: _call("GET", f"/prompt-sets/{prop}/versions"),
            [key for key, _ in PROPERTIES],
        )
        return [
            {
                "key": key,
                "label": label,
                "versions": [_with_time(row) for row in (data or {}).get("versions", [])],
                "error": error,
            }
            for (key, label), (data, error) in zip(PROPERTIES, answers, strict=True)
        ]


def _context(**extra: Any) -> dict[str, Any]:
    return {
        "active_page": "analysis",
        "properties": PROPERTIES,
        "methods": METHODS,
        "renditions": RENDITIONS,
        "finding_choices": FINDING_CHOICES,
        **extra,
    }


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.replace("\n", ",").split(",") if item.strip()]


def prompt_numbers(post) -> dict[str, int]:
    """The Prompt Set Version chosen for each ticked Property; one left at the latest is not
    among them. ValueError for a value that is not a number."""
    numbers = {}
    for prop in post.getlist("properties"):
        value = str(post.get(f"prompt_number_{prop}", "")).strip()
        if not value:
            continue
        try:
            numbers[prop] = int(value)
        except ValueError:
            label = dict(PROPERTIES).get(prop, prop)
            raise ValueError(f"{label}: {value!r} is not a Prompt Set Version number.") from None
    return numbers


def pipeline_payload(post) -> dict[str, Any]:
    """The POST /pipeline body from the start form: a Run Scope (ground_truth, the default, or
    corpus), or for Selected Documents (scope custom) the ticked DOIs.

    ValueError when Selected Documents is chosen with none ticked, since the backend would
    otherwise quietly run the Ground Truth Documents, when a changed Model Parameter is out
    of bounds, when a Prompt Set Version is not a number, or when asking again and keeping the old
    answers with a seed changed to "not sent". Only Model Parameters changed from their prefilled values are sent; one changed
    to "not sent" is sent as null. The Chunk version and keyword search are sent only with the
    Retrieval Method, a chosen Prompt Set Version only for a ticked Property.
    """
    scope = str(post.get("scope", "")).strip()
    payload: dict[str, Any] = {
        "renditions": post.getlist("renditions") or ["ocr"],
        "methods": post.getlist("methods") or ["prompted", "retrieval"],
        "properties": post.getlist("properties") or [key for key, _ in PROPERTIES],
        "overwrite_extraction": "overwrite_extraction" in post,
        "overwrite_index": "overwrite_index" in post,
        "overwrite_findings": post.get("findings") == "overwrite",
        "ask_again": post.get("findings") == "ask_again",
        "benchmark": "benchmark" in post,
    }
    if scope == "custom":
        dois = [doi.strip() for doi in post.getlist("dois") if doi.strip()]
        if not dois:
            raise ValueError("No Documents selected.")
        payload["dois"] = dois
    else:
        payload["scope"] = scope if scope in SCOPES else "ground_truth"
    model = str(post.get("model", "")).strip()
    if model:
        payload["model"] = model
    chunking = str(post.get("chunking", "")).strip()
    if chunking and "retrieval" in payload["methods"]:
        payload["chunking"] = chunking
    if "keyword_search" in post and "retrieval" in payload["methods"]:
        payload["keyword_search"] = True
    numbers = prompt_numbers(post)
    if numbers:
        payload["prompt_numbers"] = numbers
    payload.update(overrides(post, CHAT_OVERRIDES, CHAT_NOT_SENT))
    if payload["ask_again"] and payload.get("seed", "") is None:
        raise ValueError(
            "Asking again and keeping the old answers needs a seed: untick “not sent” next to Seed."
        )
    return payload


def overwrite_question(post, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """(question, error) to settle before a pipeline that overwrites Findings starts.

    The question names the older runs that would change, and holds the posted fields, to post them
    again with the confirmed run ids. None when no run is affected or exactly these are
    confirmed."""
    affected, error = _call("POST", "/pipeline/affected-runs", timeout=60.0, json=payload)
    if error or not affected:
        return None, error or "The affected runs could not be counted."
    confirmed = ",".join(affected["run_ids"])
    if not confirmed or post.get("confirmed_runs") == confirmed:
        return None, None
    fields = [
        (name, value)
        for name in post
        if name not in ("csrfmiddlewaretoken", "confirmed_runs")
        for value in post.getlist(name)
    ]
    return {**affected, "fields": fields, "confirmed": confirmed}, None


def start_pipeline(request, context: dict[str, Any]) -> HttpResponse | None:
    """Start the pipeline of the posted form and redirect; None when the page should first ask
    the question now in the context."""
    try:
        payload = pipeline_payload(request.POST)
    except ValueError as exc:
        messages.error(request, str(exc))
        return redirect("analysis")
    if payload["overwrite_findings"]:
        question, error = overwrite_question(request.POST, payload)
        if error:
            messages.error(request, error)
            return redirect("analysis")
        if question:
            context["overwrite_question"] = question
            return None
    result, error = _call("POST", "/pipeline", json=payload)
    if error:
        messages.error(request, error)
    else:
        missing = result.get("missing_pdfs") or []
        seed = result.get("seed")
        messages.success(
            request,
            f"Pipeline {result.get('pipeline_id')} started for "
            f"{len(result.get('dois') or [])} Documents"
            + ("." if seed is None else f" with seed {seed}.")
            + (f" No PDF for: {', '.join(missing)}." if missing else ""),
        )
    # Redirect, so the automatic reload does not post the form again.
    return redirect("analysis")


def picker_rows(
    documents: list[dict[str, Any]], runs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """One row per Document for the Selected Documents picker.

    A Document counts as analysed when any completed Analysis Run covers it; one only in
    running or failed runs is "not yet analysed". Each Rendition shows its readiness badges.
    """
    analysed = {
        doi for run in runs if run.get("state") == "completed" for doi in run.get("dois") or []
    }
    rows = []
    for document in documents:
        statuses = document.get("renditions") or {}
        rows.append(
            {
                "doi": document["doi"],
                "in_ground_truth": bool(document.get("in_ground_truth")),
                "analysed": document["doi"] in analysed,
                "renditions": [
                    {"key": key, "label": label, **rendition_badges(statuses.get(key) or {})}
                    for key, label in RENDITIONS
                ],
            }
        )
    return rows


def scope_filter(value: str) -> str:
    """The runs table's scope filter from ?scope=; anything unknown shows all runs."""
    return value if value in dict(SCOPE_FILTERS) else "all"


def run_prompt_set_versions(run: dict[str, Any]) -> str:
    """The Prompt Set Version of each Property of a run, such as "Overpotential v3, Stability v2".
    A run stored before the numbers were recorded shows its tags instead."""
    tags = run.get("prompt_versions") or {}
    numbers = run.get("prompt_numbers") or {}
    shown = [
        f"{label} v{numbers[key]}" if key in numbers else f"{label} {tags[key]}"
        for key, label in PROPERTIES
        if key in numbers or key in tags
    ]
    return ", ".join(shown) or "not recorded"


def runs_table(
    runs: list[dict[str, Any]],
    scope: str,
    select_latest: bool = False,
    ticked: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """The rows the runs table shows for the scope filter, in the backend's order.

    Among the shown runs, the newest completed one of each group is marked latest; the backend
    gives each run its `group`, the same for repeats of one setup. The ticked runs (those just
    posted) stay ticked; with select_latest the latest runs are ticked instead.
    """
    ticked = set(ticked)
    shown = [run for run in runs if scope == "all" or run.get("scope") == scope]
    latest: dict[str, str] = {}
    for run in sorted(shown, key=lambda run: run.get("started_at") or "", reverse=True):
        if run.get("state") == "completed":
            latest.setdefault(run["group"], run["id"])
    latest_ids = set(latest.values())
    return [
        {
            **run,
            "prompt_set_versions": run_prompt_set_versions(run),
            "latest": run["id"] in latest_ids,
            "ticked": run["id"] in latest_ids if select_latest else run["id"] in ticked,
        }
        for run in shown
    ]


def add_not_covered(
    rows: list[dict[str, Any]], documents: list[dict[str, Any]], error: str | None
) -> None:
    """Give each corpus run among the rows the Corpus Documents it does not cover: those added
    later, or not ready when it ran. When the Documents could not be listed the rows keep
    not_covered None and carry the error instead.

    GET /corpus gives the same, but lists every Document a second time to do so."""
    dois = sorted(document["doi"] for document in documents)
    for row in rows:
        if row.get("scope") != "corpus":
            continue
        covered = set(row.get("dois") or [])
        row["not_covered"] = None if error else [doi for doi in dois if doi not in covered]
        row["not_covered_error"] = error


def _ticked(run_ids: list[str]) -> list[str]:
    return [run_id.strip() for run_id in run_ids if run_id.strip()]


def benchmark_context(run_ids: list[str]) -> dict[str, Any]:
    """The page context of benchmarking the ticked runs: the report, or an error."""
    if not run_ids:
        return {"action_error": NO_RUNS_SELECTED}
    report, error = _call("POST", "/benchmark", timeout=60.0, json={"run_ids": run_ids})
    if error and error.endswith(NO_GROUND_TRUTH):
        return {
            "benchmark_notice": f"{NO_GROUND_TRUTH}: the ticked runs have nothing to benchmark."
        }
    if error:
        return {"action_error": error}
    return {
        "benchmark": report,
        # For the CSV downloads: also the runs without rows, whose Prompt Set Versions still
        # decide which few-shot Documents are left out.
        "benchmark_run_ids": ",".join(run_ids),
    }


def delete_runs(request, run_ids: list[str]) -> int:
    """Delete each Analysis Run in the backend, report how it went as messages, and return
    how many were deleted."""
    run_ids = _ticked(run_ids)
    if not run_ids:
        messages.error(request, NO_RUNS_SELECTED)
        return 0
    deleted, findings_removed = 0, 0
    for run_id in run_ids:
        result, error = _call("DELETE", f"/analysis/runs/{quote(run_id, safe='')}")
        if error:
            messages.error(request, error)
            continue
        deleted += 1
        findings_removed += int(result.get("findings_removed") or 0)
    if deleted:
        messages.success(
            request,
            f"Deleted {deleted} Analysis Run(s); {findings_removed} Property Findings removed.",
        )
    return deleted


def analysis_page(request):
    context = _context()

    if request.method == "POST":
        action = str(request.POST.get("action", "")).strip()
        if action == "start_pipeline":
            if response := start_pipeline(request, context):
                return response
        elif action == "cancel_pipeline":
            _, error = _call("POST", "/pipeline/cancel")
            if error:
                messages.error(request, error)
            else:
                messages.success(request, "Cancelling: the pipeline stops after the current step.")
            return redirect("analysis")
        elif action == "delete_runs":
            delete_runs(request, request.POST.getlist("run_ids"))
            return redirect("analysis")
        elif action == "benchmark":
            context.update(benchmark_context(_ticked(request.POST.getlist("run_ids"))))
        else:
            context["action_error"] = f"Unknown action {action!r}."

    # The versions load beside the rest: without Neo4j they too take until the timeout.
    with ThreadPoolExecutor(max_workers=1) as pool:
        prompt_set_versions = pool.submit(prompt_set_version_choices)
        pipeline_status, context["pipeline_status_error"] = _call("GET", "/pipeline/status")
        analysis_status, context["analysis_status_error"] = _call("GET", "/analysis/status")
        runs, context["runs_error"] = _call("GET", "/analysis/runs")
        listing, context["documents_error"] = _call("GET", "/documents")
        context["chat_models"] = chat_model_choices()
        context["chunk_versions"] = chunk_version_choices()
        context["prompt_set_versions"] = prompt_set_versions.result()
    documents = (listing or {}).get("documents", [])
    context["pipeline_status"] = pipeline_status
    context["analysis_status"] = analysis_status
    context["runs"] = (runs or {}).get("runs", [])
    context["scope_filters"] = SCOPE_FILTERS
    context["scope_filter"] = scope_filter(str(request.GET.get("scope", "")))
    context["runs_shown"] = runs_table(
        context["runs"],
        context["scope_filter"],
        # A POST keeps the ticks it posted, even from a ?select=latest page.
        select_latest=request.method == "GET" and request.GET.get("select") == "latest",
        ticked=_ticked(request.POST.getlist("run_ids")),
    )
    add_not_covered(context["runs_shown"], documents, context["documents_error"])
    # The backend sends langfuse_session_url only for a run it traced and can link to.
    context["show_langfuse"] = any(row.get("langfuse_session_url") for row in context["runs_shown"])
    context["picker"] = picker_rows(documents, context["runs"])
    running = any(
        (status or {}).get("state") == "running" for status in (pipeline_status, analysis_status)
    )
    context["running"] = running
    # Reload while work runs, but not right after a POST (the browser would resubmit it).
    context["refresh_seconds"] = REFRESH_SECONDS if running and request.method == "GET" else None
    if context.get("benchmark") is None and pipeline_status:
        context["pipeline_benchmark"] = pipeline_status.get("benchmark")
    return render(request, "webapp/analysis.html", context)


def analysis_run_page(request, run_id: str):
    if request.method == "POST":
        action = str(request.POST.get("action", "")).strip()
        if action != "delete":
            messages.error(request, f"Unknown action {action!r}.")
            return redirect("analysis_run", run_id=run_id)
        if delete_runs(request, [run_id]):
            return redirect("analysis")
        return redirect("analysis_run", run_id=run_id)
    data, error = _call("GET", f"/analysis/runs/{quote(run_id, safe='')}/findings")
    context = _context(run_id=run_id, run_error=error)
    if data:
        context["run"] = data["run"]
        findings = data["findings"]
        property_filter = str(request.GET.get("property", "")).strip()
        if property_filter:
            findings = [f for f in findings if f["property"] == property_filter]
        context["property_filter"] = property_filter
        context["findings"] = sorted(findings, key=lambda f: (f["doi"], f["property"]))
        failed = data.get("failed") or []
        context["failed_count"] = len(failed)
        context["failed_shown"] = failed[:FAILED_SHOWN]
        context["failed_more"] = len(failed[FAILED_SHOWN:])
        # Each Finding links to the Trace that produced it, a reused one to an earlier run's.
        context["show_traces"] = any(f.get("langfuse_trace_url") for f in context["findings"])
    return render(request, "webapp/analysis_run.html", context)


def _csv_download(method: str, endpoint: str, file_name: str, **kwargs) -> HttpResponse:
    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.request(method, _url(endpoint), **kwargs)
    except Exception as exc:
        return HttpResponse(f"{endpoint} failed: {exc}", status=502, content_type="text/plain")
    if not response.is_success:
        return HttpResponse(
            _error_detail(response), status=response.status_code, content_type="text/plain"
        )
    download = HttpResponse(response.content, content_type="text/csv; charset=utf-8")
    download["Content-Disposition"] = f'attachment; filename="{file_name}"'
    return download


def run_findings_csv(request, run_id: str):
    return _csv_download(
        "GET", f"/analysis/runs/{quote(run_id, safe='')}/findings.csv", f"findings_{run_id}.csv"
    )


def benchmark_csv(request):
    """?runs=a,b; with no runs it downloads nothing and says so on the Analysis page."""
    kind = "documents.csv" if request.GET.get("format") == "documents" else "csv"
    run_ids = _split(str(request.GET.get("runs", "")))
    if not run_ids:
        messages.error(request, NO_RUNS_SELECTED)
        return redirect("analysis")
    name = "benchmark_documents.csv" if kind == "documents.csv" else "benchmark.csv"
    return _csv_download("POST", f"/benchmark?format={kind}", name, json={"run_ids": run_ids})


def analysis_export(request):
    """format=findings|matrix&run_ids=a&run_ids=b, as query or as the posted runs form.

    Proxies the backend's POST /corpus/export: the Property Findings or the Reporting Matrix
    of the ticked runs. With none ticked it exports nothing and says so on the Analysis page,
    rather than letting the backend pick its newest Corpus runs.
    """
    params = request.POST if request.method == "POST" else request.GET
    endpoint_format, file_name = EXPORT_FORMATS.get(
        str(params.get("format", "")), EXPORT_FORMATS["findings"]
    )
    run_ids = _ticked(params.getlist("run_ids"))
    if not run_ids:
        messages.error(request, NO_RUNS_SELECTED)
        return redirect("analysis")
    return _csv_download(
        "POST", f"/corpus/export?format={endpoint_format}", file_name, json={"run_ids": run_ids}
    )
