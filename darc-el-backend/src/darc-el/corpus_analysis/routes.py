"""HTTP routes of Corpus Analysis: the overview and the export of Findings and the Reporting
Matrix."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request, Response
from infra.errors import upstream
from pydantic import BaseModel, Field

from .reporting import (
    combined_findings_csv,
    latest_corpus_run_ids,
    matrix_to_csv,
    overview,
    reporting_matrix,
)

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

router = APIRouter()


def _workspace(request: Request) -> AbstractContextManager[Any]:
    """A fresh Workspace for this request; whoever takes it closes it."""
    return request.app.state.workspace()


@router.get(
    "/corpus",
    summary="Corpus Analysis overview",
    description=(
        "How many Documents the Corpus holds and how many are extracted and indexed per "
        "Rendition, every Document whose Text Extraction or Indexing failed (or is Stale), and "
        "the Corpus runs (scope corpus) with the Documents each does not cover. Start a Corpus "
        "Analysis with POST /pipeline and scope corpus."
    ),
)
def corpus_overview(request: Request) -> dict[str, Any]:
    with _workspace(request) as workspace:
        listing = workspace.corpus().list_documents()
        with upstream("Analysis store"):
            runs = workspace.analysis_store().list_runs()
    return overview(listing, runs)


class CorpusExportRequest(BaseModel):
    run_ids: list[str] | None = Field(
        default=None,
        description=(
            "Runs to export; empty = the newest completed Corpus run per method x Rendition x model."
        ),
    )


@router.post(
    "/corpus/export",
    summary="Export a Corpus Analysis",
    description=(
        "`?format=findings.csv`: the Property Findings of all chosen runs, one row per value, "
        "with in_ground_truth and few_shot_example flags (an example in the latest Prompt Set "
        "Versions or in one the runs used, as in the Benchmark). `?format=matrix.csv` (or `matrix` for "
        "JSON): the Reporting Matrix, one row per Document of the chosen runs (the whole Corpus "
        "if one of them has scope `corpus`) and one column per Property x run, "
        "each cell yes, unverified (Reported, evidence not Verified), no, failed, or empty (not "
        "analysed)."
    ),
    responses={
        400: {"description": "Unknown run, nothing to export, or invalid Prompt Set."},
        502: {"description": "Neo4j failed."},
        503: {"description": "Neo4j cannot be reached."},
    },
)
def corpus_export(
    request: Request, payload: CorpusExportRequest, format: str = "findings.csv"
) -> Any:
    if format not in {"findings.csv", "matrix.csv", "matrix"}:
        raise ValueError("format must be findings.csv, matrix.csv or matrix")

    with _workspace(request) as workspace:
        with upstream("Analysis store"):
            store = workspace.analysis_store()
            run_ids = payload.run_ids or latest_corpus_run_ids(store.list_runs())
            found = {run_id: store.get_run(run_id) for run_id in run_ids}
        if not run_ids:
            raise ValueError("no completed Corpus runs to export")
        # Runs named in the body, not the path: an unknown one makes the request invalid.
        unknown = [run_id for run_id, run in found.items() if run is None]
        if unknown:
            raise ValueError(f"No Analysis Run with id {', '.join(unknown)}")
        with upstream("Analysis store"):
            runs = [(run, store.run_findings(run_id)) for run_id, run in found.items()]
        few_shot = workspace.few_shot_dois(run for run, _ in runs)
        with upstream("Ground Truth store"):
            truth = workspace.ground_truth
        corpus_dois = workspace.corpus().pdfs()
    ground_truth = set(truth.dois()) if truth else set()
    if format == "findings.csv":
        content, name = combined_findings_csv(runs, ground_truth, few_shot), "corpus_findings.csv"
    else:
        matrix = reporting_matrix(runs, corpus_dois, ground_truth, few_shot)
        if format == "matrix":
            return matrix.model_dump(mode="json")
        content, name = matrix_to_csv(matrix), "reporting_matrix.csv"
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )
