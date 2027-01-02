"""The Pipeline as a Background Operation.

`start(request)` returns the setup step. Given a Workspace, the setup builds the Pipeline, checks
that its Analysis Methods are set up and finds the Documents in scope, then returns the launch
description: the work, its first status fields, the start message and the reply. The work runs
the stages and reports through the operation interface, so the server's runner, the CLI's
printing operation and a test's recording fake all run it.

The status shows the stage, the item being worked on with `done`/`total`, the finished stage
reports and the run ids. Each finished item, stage and started run is also announced, for a
watcher that prints them; the status does not keep them.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any, Protocol

from analysis import AnalysisRun, FindingOutcome
from indexing import IndexOutcome
from infra.background_operations import Launch, OperationInterface
from infra.clock import utc_now
from infra.errors import upstream
from text_extraction import FileOutcome

from .stages import Pipeline, PipelineEvents, PipelineReport, PipelineRequest, StageReport

KIND = "pipeline"


class PipelineWorkspace(Protocol):
    """What the Pipeline needs from the Workspace."""

    def pipeline(self, retrieval: bool | None = None) -> Pipeline:
        """The Pipeline with its stages; `retrieval` as for the Analysis Methods."""
        ...


def new_report() -> PipelineReport:
    return PipelineReport(id=uuid.uuid4().hex[:12], started_at=utc_now())


def start(
    request: PipelineRequest,
    *,
    retrieval: bool | None = None,
    report: PipelineReport | None = None,
) -> Callable[[PipelineWorkspace], Launch]:
    """The setup step of the Pipeline for `request`.

    `retrieval` is passed to the Workspace (see `Workspace.methods`). The work fills in
    `report`, so a caller that passes one can read it afterwards. The setup raises ValueError
    when no requested Document has a PDF, a Prompt Set is invalid, the Chunk version is unknown,
    `prompt_numbers` names a Property outside the request or the seed given to ask again with is
    used, PromptSetNotFound when a chosen Prompt
    Set Version does not exist, FileNotFoundError when the PDF source folder is missing,
    NotConfigured when an Analysis Method is
    not set up, and Unavailable when a store or model cannot be set up otherwise.
    """
    report = report or new_report()

    def setup(workspace: PipelineWorkspace) -> Launch:
        with upstream("Pipeline setup", invalid_request=True):
            pipeline = workspace.pipeline(retrieval)
            pipeline.check(request)
            dois, missing, _ = pipeline.scope(request)
            seeded = pipeline.with_seed(request, dois)

        def work(operation: OperationInterface) -> dict[str, Any]:
            finished = pipeline.run(seeded, _events(operation), operation.cancelled, report)
            return {
                "state": finished.state,
                "message": f"Pipeline {finished.state}.",
                "benchmark": (
                    finished.benchmark.model_dump(mode="json", exclude={"documents"})
                    if finished.benchmark
                    else None
                ),
            }

        return Launch(
            work,
            fields={
                "pipeline_id": report.id,
                "started_at": report.started_at,
                "stage": "extraction",
                "done": 0,
                "total": None,
                "stages": [],
                "run_ids": [],
                "scope": pipeline.run_scope(request),
            },
            message="Pipeline started.",
            reply={
                "status": "started",
                "pipeline_id": report.id,
                "dois": dois,
                "missing_pdfs": missing,
                **({"seed": seeded.seed} if seeded.ask_again else {}),
            },
        )

    return setup


def _events(operation: OperationInterface) -> PipelineEvents:
    """The Pipeline's progress as status fields and announcements."""
    stages: list[dict[str, Any]] = []
    run_ids: list[str] = []

    def item(stage: str, current: str, outcome: Any, done: int, total: int) -> None:
        """One finished file, Document or Finding of `stage`."""
        operation.update(stage=stage, current=current, done=done, total=total)
        operation.announce(
            {
                "kind": stage,
                "outcome": outcome.model_dump(mode="json"),
                "done": done,
                "total": total,
            }
        )

    def on_stage(stage: StageReport) -> None:
        stages.append(stage.model_dump(mode="json"))
        operation.update(stages=list(stages), current=None)
        operation.announce({"kind": "stage", **stages[-1]})

    def on_extraction(outcome: FileOutcome, done: int, total: int) -> None:
        current = f"{outcome.method.value}:{outcome.source}"
        item("extraction", current, outcome, done, total)

    def on_index(outcome: IndexOutcome, done: int, total: int) -> None:
        item("indexing", outcome.doi, outcome, done, total)

    def on_run_start(run: AnalysisRun) -> None:
        run_ids.append(run.id)
        operation.update(
            stage="analysis",
            run_ids=list(run_ids),
            current=f"{run.method.value}/{run.rendition.value}",
            done=0,
            total=run.total,
        )
        operation.announce(
            {
                "kind": "run",
                "id": run.id,
                "method": run.method.value,
                "rendition": run.rendition.value,
                "documents": len(run.dois),
                "properties": len(run.properties),
            }
        )

    def on_finding(run: AnalysisRun, outcome: FindingOutcome) -> None:
        current = f"{run.method.value}:{outcome.doi}:{outcome.property.value}"
        item("analysis", current, outcome, len(run.outcomes), run.total)

    return PipelineEvents(
        on_stage=on_stage,
        on_extraction=on_extraction,
        on_index=on_index,
        on_run_start=on_run_start,
        on_finding=on_finding,
    )
