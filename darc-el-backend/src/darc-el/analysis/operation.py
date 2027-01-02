"""An Analysis Run as a Background Operation.

`start(request)` returns the setup step. Given a Workspace, the setup builds the run service and
plans the run (Documents, Prompt Set versions, model), then returns the launch description: the
work, its first status fields, the start message and the reply. The work executes the run and
reports each Finding through the operation interface, so the server's runner, the CLI's printing
operation and a test's recording fake all run it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from infra import tracing
from infra.background_operations import Launch, OperationInterface
from infra.errors import upstream

from .models import AnalysisRun, AnalysisRunRequest, FindingOutcome, StoredFinding
from .runs import AnalysisRunService

KIND = "analysis"


class AnalysisWorkspace(Protocol):
    """What an Analysis Run needs from the Workspace."""

    def analysis_run_service(self, retrieval: bool | None = None) -> AnalysisRunService:
        """The run service; with `retrieval` True, NotConfigured without the retrieval inputs."""
        ...


def run_payload(run: AnalysisRun, with_outcomes: bool = True) -> dict[str, Any]:
    """A run as the HTTP interface shows it: its fields, its group, its summary and, when it was
    traced and the links are configured, its Langfuse Session link."""
    payload = run.model_dump(mode="json", exclude=None if with_outcomes else {"outcomes"})
    payload["group"] = run.group
    payload["summary"] = run.summary()
    payload["langfuse_session_url"] = session_link(run)
    return payload


def session_link(run: AnalysisRun) -> str | None:
    """The run's Langfuse Session page: None unless it was traced and the links are configured."""
    return tracing.session_url(run.id) if run.traced else None


def finding_payload(finding: StoredFinding) -> dict[str, Any]:
    """A Finding as the HTTP interface shows it: its fields and, when it has a Trace and the
    links are configured, the link to the Langfuse Trace that produced it."""
    payload = finding.model_dump(mode="json")
    payload["langfuse_trace_url"] = tracing.trace_url(finding.trace_id)
    return payload


def start(
    request: AnalysisRunRequest, *, retrieval: bool | None = None
) -> Callable[[AnalysisWorkspace], Launch]:
    """The setup step of an Analysis Run for `request`.

    `retrieval` is passed to the Workspace's run service (see `Workspace.methods`). The setup
    raises ValueError when there is nothing to analyse, `prompt_numbers` names a Property
    outside the request or the seed given to ask again with is used, PromptSetNotFound when a Property has no Prompt Set or not the chosen
    version, ServiceUnavailable when Neo4j cannot be reached, NotConfigured when the
    method is not set up, and Unavailable when the store or the model cannot be set up otherwise.
    """

    def setup(workspace: AnalysisWorkspace) -> Launch:
        with upstream("Analysis Run setup", invalid_request=True):
            service = workspace.analysis_run_service(retrieval)
            run, prompt_sets, asker = service.plan(request)

        def work(operation: OperationInterface) -> dict[str, Any]:
            def on_progress(current: AnalysisRun, outcome: FindingOutcome) -> None:
                operation.progress(
                    outcome.model_dump(mode="json"),
                    done=len(current.outcomes),
                    total=current.total,
                    current=f"{outcome.doi}:{outcome.property.value}",
                )

            finished = service.execute(
                run,
                prompt_sets,
                asker,
                request.stored_findings,
                on_progress,
                operation.cancelled,
            )
            return {
                "state": finished.state,
                "summary": finished.summary(),
                "message": finished.message,
            }

        return Launch(
            work,
            fields={
                "run_id": run.id,
                "started_at": run.started_at,
                "method": run.method.value,
                "rendition": run.rendition.value,
                "model": run.model,
                "done": 0,
                "total": run.total,
                "recent": [],
                "summary": None,
                "langfuse_session_url": session_link(run),
            },
            message="Analysis Run started.",
            reply={"status": "started", "run": run_payload(run)},
        )

    return setup
