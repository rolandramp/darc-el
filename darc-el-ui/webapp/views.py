from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote

import httpx
from django.conf import settings
from django.shortcuts import render

from webapp.health import check_all


def _fetch_json(client: httpx.Client, endpoint: str) -> tuple[dict[str, Any] | None, str | None]:
    url = f"{settings.BACKEND_BASE_URL}{endpoint}"
    try:
        response = client.get(url)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            return None, f"Unexpected response format from {endpoint}"
        return data, None
    except Exception as exc:
        return None, str(exc)


def _base_context(active_page: str) -> dict[str, Any]:
    return {
        "backend_base_url": settings.BACKEND_BASE_URL,
        "active_page": active_page,
    }


def _parse_response_payload(response: httpx.Response) -> dict[str, Any] | None:
    try:
        payload = response.json()
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _documents_context(context: dict[str, Any]) -> dict[str, Any]:
    endpoint_url = f"{settings.BACKEND_BASE_URL}/documents"
    try:
        with httpx.Client(timeout=20.0) as client:
            response = client.get(endpoint_url)
    except Exception as exc:
        context["document_error"] = f"Document list request failed: {exc}"
        context["documents"] = []
        return context

    payload = _parse_response_payload(response)
    if response.is_success and payload:
        documents = payload.get("documents")
        if isinstance(documents, list):
            context["documents"] = documents
        else:
            context["documents"] = []
            context["document_error"] = "Backend returned an unexpected documents payload format."
        return context

    if payload and "detail" in payload:
        detail = payload["detail"]
    elif payload:
        detail = json.dumps(payload)
    else:
        detail = response.text or "Unknown documents list error"

    context["document_error"] = f"Backend returned {response.status_code}: {detail}"
    context["documents"] = []
    return context


def home(request):
    context = _base_context(active_page="home")
    return render(request, "webapp/index.html", context)


def monitor(request):
    services = check_all()
    backend = next((s for s in services if s.url == settings.SERVICE_HEALTH_URLS["backend"]), None)
    with httpx.Client(timeout=8.0) as client:
        llm_payload, llm_error = _fetch_json(client, "/llm/status")

    context = _base_context(active_page="monitor")
    context.update(
        {
            "services": services,
            "ui_version": settings.UI_VERSION,
            "backend_version": backend.version if backend and backend.version else None,
            "services_up": sum(1 for service in services if service.state == "up"),
            "llm_payload": llm_payload,
            "llm_error": llm_error,
        }
    )
    return render(request, "webapp/moitor.html", context)


def document_page(request):
    context = _base_context(active_page="document")

    if request.method == "POST":
        action = str(request.POST.get("action", "upload")).strip().lower()
        if action == "delete":
            file_name = str(request.POST.get("file_name", "")).strip()
            if not file_name:
                context["document_error"] = "Missing file name for delete action."
            else:
                delete_url = f"{settings.BACKEND_BASE_URL}/documents/{quote(file_name, safe='')}"
                try:
                    with httpx.Client(timeout=20.0) as client:
                        response = client.delete(delete_url)
                except Exception as exc:
                    context["document_error"] = f"Delete request failed: {exc}"
                else:
                    payload = _parse_response_payload(response)
                    if response.is_success:
                        context["upload_success"] = payload or {
                            "status": "completed",
                            "detail": "Document deletion completed.",
                        }
                    else:
                        if payload and "detail" in payload:
                            detail = payload["detail"]
                        elif payload:
                            detail = json.dumps(payload)
                        else:
                            detail = response.text or "Unknown delete error"
                        context["document_error"] = f"Backend returned {response.status_code}: {detail}"
        else:
            files = request.FILES.getlist("files")
            if not files:
                context["upload_error"] = "Please select at least one file before uploading."
            else:
                multipart_files: list[tuple[str, tuple[str, bytes, str]]] = []
                for file_obj in files:
                    content_type = file_obj.content_type or "application/octet-stream"
                    multipart_files.append(("files", (file_obj.name, file_obj.read(), content_type)))

                upload_url = f"{settings.BACKEND_BASE_URL}/upload"
                try:
                    with httpx.Client(timeout=60.0) as client:
                        response = client.post(upload_url, files=multipart_files)
                except Exception as exc:
                    context["upload_error"] = f"Upload request failed: {exc}"
                else:
                    payload = _parse_response_payload(response)
                    context["selected_file_count"] = len(files)

                    if response.is_success:
                        context["upload_success"] = payload or {
                            "status": "completed",
                            "detail": "Upload completed but response payload was not JSON.",
                        }
                    else:
                        if payload and "detail" in payload:
                            error_detail = payload["detail"]
                        elif payload:
                            error_detail = json.dumps(payload)
                        else:
                            error_detail = response.text or "Unknown upload error"
                        context["upload_error"] = f"Backend returned {response.status_code}: {error_detail}"

    context = _documents_context(context)
    return render(request, "webapp/document.html", context)


def model_interaction(request):
    context = _base_context(active_page="model")

    if request.method != "POST":
        return render(request, "webapp/model.html", context)

    prompt = str(request.POST.get("prompt", "")).strip()
    system_prompt = str(request.POST.get("system_prompt", "")).strip()

    context["prompt_value"] = prompt
    context["system_prompt_value"] = system_prompt

    if not prompt:
        context["model_error"] = "Please enter a prompt before sending the request."
        return render(request, "webapp/model.html", context)

    payload: dict[str, Any] = {"prompt": prompt}
    if system_prompt:
        payload["system_prompt"] = system_prompt

    endpoint_url = f"{settings.BACKEND_BASE_URL}/llm/default-model"
    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(endpoint_url, json=payload)
    except Exception as exc:
        context["model_error"] = f"Request failed: {exc}"
        return render(request, "webapp/model.html", context)

    response_payload = _parse_response_payload(response)
    if response.is_success:
        context["model_success"] = response_payload or {
            "status": "completed",
            "detail": "Response completed but payload was not JSON.",
        }
        return render(request, "webapp/model.html", context)

    if response_payload and "detail" in response_payload:
        error_detail = response_payload["detail"]
    elif response_payload:
        error_detail = json.dumps(response_payload)
    else:
        error_detail = response.text or "Unknown model interaction error"

    context["model_error"] = f"Backend returned {response.status_code}: {error_detail}"
    return render(request, "webapp/model.html", context)
