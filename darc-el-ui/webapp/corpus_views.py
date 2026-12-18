"""Corpus page: run a Corpus Analysis (both Analysis Methods over every Document, no
Benchmark), download its Property Findings and its Reporting Matrix as CSV, delete the
Analysis Runs of a Corpus Analysis, and delete Documents that are not ready.

Like the Analysis page it keeps no state; the pipeline and the runs live in the backend.
"""

from __future__ import annotations

from django.contrib import messages
from django.shortcuts import redirect, render

from webapp.analysis_views import (
    REFRESH_SECONDS,
    _call,
    _context,
    _csv_download,
    chat_model_choices,
    delete_runs,
    pipeline_payload,
)
from webapp.document_views import delete_document

EXPORT_FORMATS = {
    "findings": ("findings.csv", "corpus_findings.csv"),
    "matrix": ("matrix.csv", "reporting_matrix.csv"),
}


def corpus_payload(post) -> dict:
    """The POST /pipeline body for a Corpus Analysis: every Document, no Benchmark."""
    payload = pipeline_payload(post)
    payload.pop("dois", None)
    payload.update(scope="corpus", benchmark=False)
    return payload


def corpus_page(request):
    if request.method == "POST":
        action = str(request.POST.get("action", "")).strip()
        if action == "start_pipeline":
            result, error = _call("POST", "/pipeline", json=corpus_payload(request.POST))
            if error:
                messages.error(request, error)
            else:
                messages.success(
                    request,
                    f"Corpus Analysis {result.get('pipeline_id')} started for "
                    f"{len(result.get('dois') or [])} Documents.",
                )
        elif action == "cancel_pipeline":
            _, error = _call("POST", "/pipeline/cancel")
            if error:
                messages.error(request, error)
            else:
                messages.success(request, "Cancelling: the pipeline stops after the current step.")
        elif action == "delete_runs":
            delete_runs(request, request.POST.getlist("run_ids"))
        elif action == "delete_document":
            delete_document(request)
        else:
            messages.error(request, f"Unknown action {action!r}.")
        # Redirect, so the automatic reload does not post the form again.
        return redirect("corpus")

    context = _context(active_page="corpus")
    overview, context["overview_error"] = _call("GET", "/corpus", timeout=60.0)
    pipeline_status, context["pipeline_status_error"] = _call("GET", "/pipeline/status")
    analysis_status, context["analysis_status_error"] = _call("GET", "/analysis/status")
    context["overview"] = overview
    context["runs"] = (overview or {}).get("runs", [])
    context["latest_run_ids"] = set((overview or {}).get("latest_run_ids", []))
    context["readiness"] = sorted(((overview or {}).get("readiness") or {}).items())
    context["pipeline_status"] = pipeline_status
    context["analysis_status"] = analysis_status
    context["chat_models"] = chat_model_choices()
    running = any(
        (status or {}).get("state") == "running" for status in (pipeline_status, analysis_status)
    )
    context["running"] = running
    context["refresh_seconds"] = REFRESH_SECONDS if running else None
    return render(request, "webapp/corpus.html", context)


def corpus_export(request):
    """format=findings|matrix&run_ids=a&run_ids=b (none: the newest Corpus runs), as query or
    as the posted runs form (which also holds Delete selected runs)."""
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
