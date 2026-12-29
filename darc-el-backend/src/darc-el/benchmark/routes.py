"""HTTP route of Benchmark: score Analysis Runs against the Ground Truth, as JSON or CSV."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request, Response
from infra.errors import upstream
from pydantic import BaseModel, Field

from .output import documents_to_csv, rows_to_csv

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

router = APIRouter()


def _workspace(request: Request) -> AbstractContextManager[Any]:
    """A fresh Workspace for this request; whoever takes it closes it."""
    return request.app.state.workspace()


class BenchmarkRequest(BaseModel):
    run_ids: list[str] | None = Field(
        default=None,
        description=(
            "Runs to score; empty = the newest completed run per method x Rendition x model x "
            "temperature x max_tokens x top_p x reasoning_effort x seed x presence_penalty x "
            "top_k x use_json_schema x settings (e.g. the Chunk version's values) x the "
            "Prompt Set Versions of all the run's Properties. "
            "Runs stored before the Model Parameters were recorded form their own group; runs "
            "stored before a later parameter group with new runs that do not send it, and those stored before use_json_schema with runs that have it on."
        ),
    )


@router.post(
    "/benchmark",
    summary="Benchmark Analysis Runs against the Ground Truth",
    description=(
        "Scores each run x Property: Reported precision/recall/F1/accuracy, value precision and "
        "recall within ±5 % (Overpotential, Stability), and the unverified-evidence rate. "
        "Only the runs' Ground Truth Documents are scored, without the few-shot example Documents "
        "of the latest Prompt Set Versions and of those any of the runs used; "
        "a run with none of them gets no rows, and when no run has any the answer is a 400 "
        "with the detail `No Ground Truth Documents in scope`. "
        "`possibly_incomplete` names the scored Documents whose PDF has only one page. "
        "`?format=csv` returns the metrics table, "
        "`?format=documents.csv` the per-Document scores."
    ),
    responses={
        400: {
            "description": (
                "Unknown run, or nothing to benchmark: no runs, or "
                "`No Ground Truth Documents in scope`."
            )
        },
        404: {"description": "There is no Ground Truth."},
        502: {"description": "Neo4j failed."},
        503: {"description": "Neo4j cannot be reached."},
    },
)
def benchmark_runs(request: Request, payload: BenchmarkRequest, format: str = "json") -> Any:
    if format not in {"json", "csv", "documents.csv"}:
        raise ValueError("format must be json, csv or documents.csv")

    with _workspace(request) as workspace:
        with upstream("Analysis store"):
            workspace.analysis_store()  # first, so a store that cannot be set up is a 502
        with upstream("Benchmark", invalid_request=True):
            service = workspace.benchmark_service()
            report = service.benchmark(payload.run_ids or service.latest_run_ids())
    if format == "json":
        return report.model_dump(mode="json")
    content = rows_to_csv(report) if format == "csv" else documents_to_csv(report)
    name = "benchmark.csv" if format == "csv" else "benchmark_documents.csv"
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )
