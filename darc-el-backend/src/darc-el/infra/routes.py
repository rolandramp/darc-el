"""The routes about the server itself rather than any slice: health and LLM status."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from infra.version import backend_version

router = APIRouter()


@router.get(
    "/health",
    summary="Health check",
    description="Returns a lightweight service health indicator and the backend version.",
    response_description="Service health status and version.",
)
def health() -> dict[str, str]:
    return {"status": "ok", "version": backend_version()}


@router.get(
    "/llm/status",
    summary="Get LLM provider status",
    description="Returns runtime status and configuration visibility for enabled LLM providers.",
    response_description="LLM client status payload.",
)
def llm_status(request: Request) -> dict[str, Any]:
    llm_client_service = request.app.state.llm_client_service
    return llm_client_service.status_payload()
