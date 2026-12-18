"""Analysis page: start the pipeline for a Run Scope (the Ground Truth Documents, the whole
Corpus or Selected Documents), follow its progress, browse and delete Analysis Runs and their
Property Findings, benchmark runs against the Ground Truth, and export the Property Findings
and the Reporting Matrix of runs as CSV.

All data comes from the backend API; the UI keeps no state of its own. CSV downloads
are proxied, because the browser cannot reach the backend's compose host name.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote

import httpx
from django.conf import settings
from django.contrib import messages
from django.http import HttpResponse
from django.shortcuts import redirect, render

from webapp.readiness import rendition_badges

PROPERTIES = [
    ("overpotential", "Overpotential"),
    ("activation_energy", "Activation Energy"),
    ("stability", "Stability"),
    ("economic_viability", "Economic Viability"),
]
METHODS = [("prompted", "Prompted (few-shot, page by page)"), ("retrieval", "Retrieval (RAG)")]
RENDITIONS = [("ocr", "OCR"), ("pypdf", "pypdf")]
# The Run Scopes the start form offers; "custom" sends the picked DOIs instead of a scope.
SCOPES = {"ground_truth", "corpus"}

# Export format -> (backend POST /corpus/export format, download file name).
EXPORT_FORMATS = {
    "findings": ("findings.csv", "findings.csv"),
    "matrix": ("matrix.csv", "reporting_matrix.csv"),
}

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
        return {"options": [], "default": None, "error": error or "no registry"}
    registry = data.get("registry", {})
    providers = registry.get("providers", {})
    keys = data.get("keys", {})
    options = []
    for name, model in registry.get("models", {}).items():
        if model.get("role") not in (None, "", "chat"):
            continue
        provider = model.get("provider", "")
        needs_key = bool(providers.get(provider, {}).get("requires_key"))
        missing = needs_key and keys.get(provider, {}).get("source", "none") == "none"
        options.append({"name": name, "provider": provider, "disabled": missing})
    return {"options": options, "default": registry.get("default_model"), "error": None}


def _context(**extra: Any) -> dict[str, Any]:
    return {
        "backend_base_url": settings.BACKEND_BASE_URL,
        "active_page": "analysis",
        "properties": PROPERTIES,
        "methods": METHODS,
        "renditions": RENDITIONS,
        **extra,
    }


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.replace("\n", ",").split(",") if item.strip()]


def pipeline_payload(post) -> dict[str, Any]:
    """The POST /pipeline body from the start form: a Run Scope (ground_truth, the default, or
    corpus), or for Selected Documents (scope custom) the ticked DOIs.

    ValueError when Selected Documents is chosen with none ticked, since the backend would
    otherwise quietly run the Ground Truth Documents.
    """
    scope = str(post.get("scope", "")).strip()
    payload: dict[str, Any] = {
        "renditions": post.getlist("renditions") or ["ocr"],
        "methods": post.getlist("methods") or ["prompted", "retrieval"],
        "properties": post.getlist("properties") or [key for key, _ in PROPERTIES],
        "overwrite_extraction": "overwrite_extraction" in post,
        "overwrite_index": "overwrite_index" in post,
        "overwrite_findings": "overwrite_findings" in post,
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
    return payload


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


def delete_runs(request, run_ids: list[str]) -> int:
    """Delete each Analysis Run in the backend, report how it went as messages, and return
    how many were deleted."""
    run_ids = [run_id for run_id in run_ids if run_id.strip()]
    if not run_ids:
        messages.error(request, "No Analysis Runs selected.")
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
            try:
                payload = pipeline_payload(request.POST)
            except ValueError as exc:
                messages.error(request, str(exc))
                return redirect("analysis")
            result, error = _call("POST", "/pipeline", json=payload)
            if error:
                messages.error(request, error)
            else:
                missing = result.get("missing_pdfs") or []
                messages.success(
                    request,
                    f"Pipeline {result.get('pipeline_id')} started for "
                    f"{len(result.get('dois') or [])} Documents."
                    + (f" No PDF for: {', '.join(missing)}." if missing else ""),
                )
            # Redirect, so the automatic reload does not post the form again.
            return redirect("analysis")
        if action == "cancel_pipeline":
            _, error = _call("POST", "/pipeline/cancel")
            if error:
                messages.error(request, error)
            else:
                messages.success(request, "Cancelling: the pipeline stops after the current step.")
            return redirect("analysis")
        if action == "delete_runs":
            delete_runs(request, request.POST.getlist("run_ids"))
            return redirect("analysis")
        if action == "benchmark":
            run_ids = request.POST.getlist("run_ids")
            report, error = _call(
                "POST", "/benchmark", timeout=60.0, json={"run_ids": run_ids or None}
            )
            if error:
                context["action_error"] = error
            else:
                context["benchmark"] = report
                context["benchmark_run_ids"] = ",".join(
                    sorted({r["run_id"] for r in report["rows"]})
                )
        else:
            context["action_error"] = f"Unknown action {action!r}."

    pipeline_status, context["pipeline_status_error"] = _call("GET", "/pipeline/status")
    analysis_status, context["analysis_status_error"] = _call("GET", "/analysis/status")
    runs, context["runs_error"] = _call("GET", "/analysis/runs")
    documents, context["documents_error"] = _call("GET", "/documents")
    context["chat_models"] = chat_model_choices()
    context["pipeline_status"] = pipeline_status
    context["analysis_status"] = analysis_status
    context["runs"] = (runs or {}).get("runs", [])
    context["picker"] = picker_rows((documents or {}).get("documents", []), context["runs"])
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
    """?runs=a,b (empty: the newest completed run per method x Rendition x model)."""
    kind = "documents.csv" if request.GET.get("format") == "documents" else "csv"
    run_ids = _split(str(request.GET.get("runs", "")))
    name = "benchmark_documents.csv" if kind == "documents.csv" else "benchmark.csv"
    return _csv_download(
        "POST", f"/benchmark?format={kind}", name, json={"run_ids": run_ids or None}
    )


def analysis_export(request):
    """format=findings|matrix&run_ids=a&run_ids=b, as query or as the posted runs form.

    Proxies the backend's POST /corpus/export: the Property Findings or the Reporting Matrix
    of the chosen runs (none: the backend's newest Corpus runs).
    """
    params = request.POST if request.method == "POST" else request.GET
    endpoint_format, file_name = EXPORT_FORMATS.get(
        str(params.get("format", "")), EXPORT_FORMATS["findings"]
    )
    run_ids = [run_id for run_id in params.getlist("run_ids") if run_id.strip()]
    return _csv_download(
        "POST",
        f"/corpus/export?format={endpoint_format}",
        file_name,
        json={"run_ids": run_ids or None},
    )
