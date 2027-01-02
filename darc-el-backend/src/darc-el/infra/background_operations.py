"""Background Operations: the long-running work the server does one at a time.

Text Extraction, Indexing, Analysis Runs and the pipeline share models, files and Chunks, so
only one of them may run at once. This module owns that rule, the status each operation reports while
it runs, its cancel flag and the cleanup after it ends. Routes only say what work to do.

The work of an operation sees only `OperationInterface`: `update`, `progress`, `announce` and
`cancelled`. `Operation` is the server's; `PrintingOperation` runs the same work in a CLI.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import uuid
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol, TextIO, TypeVar

from infra.errors import Conflict

from .clock import utc_now

RECENT_OUTCOME_LIMIT = 20

logger = logging.getLogger(__name__)


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass(frozen=True)
class OperationKind:
    label: str  # "<label> failed: ..."
    running_name: str  # "<running_name> is running"
    idle_message: str


# Order matters: when several look busy, the first one is named.
KINDS: dict[str, OperationKind] = {
    "extraction": OperationKind(
        "Extraction", "Text Extraction", "No extraction has been requested yet."
    ),
    "figures": OperationKind(
        "Reading figures", "Reading figures", "No figures have been read yet."
    ),
    "indexing": OperationKind("Indexing", "Indexing", "No Indexing has been requested yet."),
    "pipeline": OperationKind("Pipeline", "A pipeline", "No pipeline has been started yet."),
    "analysis": OperationKind(
        "Analysis Run", "An Analysis Run", "No Analysis Run has been started yet."
    ),
}


class OperationBusy(Conflict):
    """Another operation is running or being set up."""


class NotRunning(Conflict):
    """There is no running operation of this kind to cancel."""


class OperationInterface(Protocol):
    """What the work of an operation reports through, wherever it runs."""

    @property
    def id(self) -> str:
        """This run of the operation, for instance as the Session of its Langfuse Traces."""
        ...

    def update(self, **fields: Any) -> None: ...

    def progress(
        self, outcome: dict[str, Any], *, done: int, total: int | None, current: str
    ) -> None: ...

    def announce(self, event: dict[str, Any]) -> None:
        """Tell whoever watches about an event the status does not keep, such as a finished
        stage of the Pipeline."""
        ...

    def cancelled(self) -> bool: ...


class Operation:
    """What the work of a running operation sees: its status and its cancel flag.

    The work runs in a worker thread; every method here is safe to call from it.
    """

    def __init__(self, status: dict[str, Any], cancel: threading.Event, operation_id: str) -> None:
        self._status = status
        self._cancel = cancel
        self.id = operation_id

    def update(self, **fields: Any) -> None:
        self._status.update(fields, updated_at=utc_now())

    def progress(
        self, outcome: dict[str, Any], *, done: int, total: int | None, current: str
    ) -> None:
        """Record one finished item; `recent` keeps the newest outcomes first."""
        recent = [outcome, *self._status.get("recent", [])][:RECENT_OUTCOME_LIMIT]
        self.update(done=done, total=total, current=current, recent=recent)

    def announce(self, event: dict[str, Any]) -> None:
        """Nothing: the status is all a poll sees."""

    def cancelled(self) -> bool:
        return self._cancel.is_set()


class PrintingOperation:
    """The operation interface for a CLI: the work runs in the foreground and each progress
    item is printed as `[done/total] <describe(outcome)>`, and each announced event as
    `describe_event(event)` when that gives a line. Nothing else is printed."""

    def __init__(
        self,
        describe: Callable[[dict[str, Any]], str],
        out: TextIO | None = None,
        *,
        describe_event: Callable[[dict[str, Any]], str | None] = lambda event: None,
    ) -> None:
        self.status: dict[str, Any] = {}
        self.id = _new_id()
        self._describe = describe
        self._describe_event = describe_event
        self._out = out

    def _print(self, line: str) -> None:
        out = self._out if self._out is not None else sys.stdout
        print(line, file=out)
        out.flush()

    def update(self, **fields: Any) -> None:
        self.status.update(fields)

    def progress(
        self, outcome: dict[str, Any], *, done: int, total: int | None, current: str
    ) -> None:
        self.update(done=done, total=total, current=current)
        self._print(f"[{done}/{'?' if total is None else total}] {self._describe(outcome)}")

    def announce(self, event: dict[str, Any]) -> None:
        line = self._describe_event(event)
        if line is not None:
            self._print(line)

    def cancelled(self) -> bool:
        return False


Work = Callable[[OperationInterface], dict[str, Any]]


class Closeable(Protocol):
    """What an operation works with, such as a Workspace: closed once the operation is done."""

    def close(self) -> object: ...


Resources = TypeVar("Resources", bound=Closeable)


@dataclass(frozen=True)
class Launch:
    """What a setup hands back to `BackgroundOperations.launch`: the work to run in the
    background, the status fields it starts with, and the reply to the request that started it."""

    work: Work
    fields: dict[str, Any]
    message: str
    reply: dict[str, Any]


class Slot:
    """The right to start one operation, held while the operation is set up. Use it as a context manager:
    leaving the block without calling `start` frees the slot again."""

    def __init__(self, operations: BackgroundOperations, kind: str) -> None:
        self._operations = operations
        self._kind = kind

    def __enter__(self) -> Slot:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._operations._release(self._kind)

    def start(
        self,
        work: Work,
        *,
        fields: dict[str, Any],
        message: str,
        cleanup: Iterable[Callable[[], object]] = (),
    ) -> asyncio.Task[None]:
        """Run `work` in a worker thread and return its task. Must be called on the event loop.

        The status starts as `running` with `fields`. When `work` returns, its result is merged
        into the status with `state="completed"` unless it gives its own `state`. When it raises,
        the operation is `failed`. Either way `finished_at` is set, then every `cleanup` runs; one that
        raises is logged and does not stop the others.
        """
        kind = KINDS[self._kind]
        status = self._operations.status(self._kind)
        cancel = self._operations._cancel_flag(self._kind)
        cancel.clear()
        status.clear()
        operation_id = _new_id()
        status.update(
            operation_id=operation_id,
            state="running",
            started_at=utc_now(),
            updated_at=utc_now(),
            finished_at=None,
            current=None,
        )
        status.update(fields, message=message)
        self._operations._release(self._kind)  # the running state holds the policy from here on
        operation = Operation(status, cancel, operation_id)
        closers = list(cleanup)

        async def run() -> None:
            try:
                result = await asyncio.to_thread(work, operation)
                final = {"state": "completed", **result}
            except Exception as exc:
                final = {"state": "failed", "message": f"{kind.label} failed: {exc}"}
            # One update, so a poll never sees a finished state without finished_at.
            status.update(final, finished_at=utc_now(), updated_at=utc_now(), current=None)
            for close in closers:
                try:
                    close()
                except Exception:
                    logger.exception("Cleanup after %s failed", kind.label)

        task = asyncio.create_task(run())
        self._operations._tasks[self._kind] = (
            task  # keep a reference so it is not garbage-collected
        )
        return task


class BackgroundOperations:
    def __init__(self) -> None:
        self._statuses: dict[str, dict[str, Any]] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._reserved: str | None = None
        self._kept_out_by: str | None = None
        self._taking = threading.Lock()  # checking and taking are one step, on any thread

    def status(self, kind: str) -> dict[str, Any]:
        """The live status of the current or last operation of this kind."""
        if kind not in self._statuses:
            self._statuses[kind] = {
                "state": "idle",
                "updated_at": None,
                "message": KINDS[kind].idle_message,
            }
        return self._statuses[kind]

    def running(self, kind: str) -> bool:
        return self.status(kind).get("state") == "running"

    def busy(self) -> str | None:
        """Name of what is running or being set up, if anything: an operation, or what keeps
        operations out."""
        if self._kept_out_by is not None:
            return self._kept_out_by
        if self._reserved is not None:
            return KINDS[self._reserved].running_name
        for kind, spec in KINDS.items():
            if self.running(kind):
                return spec.running_name
        return None

    def reserve(self, kind: str) -> Slot:
        """Hold the single operation slot while a operation is set up; raise OperationBusy if it is taken.

        Checking and taking happen in one step, so two requests cannot both get past it while one
        of them is still awaiting its setup.
        """
        with self._taking:
            busy = self.busy()
            if busy:
                raise OperationBusy(f"{busy} is running")
            self._reserved = kind
        return Slot(self, kind)

    @contextmanager
    def keep_out(self, name: str, reason: str = "") -> Generator[None]:
        """Let no operation start during the block, for work that would break one. Raises
        OperationBusy when one is running or being set up; `reason` ends its message. May be used
        on any thread."""
        with self._taking:
            busy = self.busy()
            if busy:
                raise OperationBusy(f"{busy} is running{reason}")
            self._kept_out_by = name
        try:
            yield
        finally:
            self._kept_out_by = None

    async def launch(
        self,
        kind: str,
        open_resources: Callable[[], Resources],
        setup: Callable[[Resources], Launch],
    ) -> dict[str, Any]:
        """Start an operation of `kind` and return the reply its setup gave.

        Holds the slot (OperationBusy if it is taken), opens the resources the operation
        works with, and runs `setup(resources)` in a worker thread. If setup raises, the
        resources are closed, the slot is freed and the error propagates. Otherwise the work
        starts and the resources are closed after it ends.
        """
        with self.reserve(kind) as slot:
            resources = open_resources()
            try:
                launch = await asyncio.to_thread(setup, resources)
                slot.start(
                    launch.work,
                    fields=launch.fields,
                    message=launch.message,
                    cleanup=[resources.close],
                )
            except BaseException:
                resources.close()
                raise
        return launch.reply

    def cancel(self, kind: str) -> None:
        """Ask the running operation to stop; its work decides when it has."""
        if not self.running(kind):
            raise NotRunning(f"No {KINDS[kind].label} is running")
        self._cancel_flag(kind).set()

    def _cancel_flag(self, kind: str) -> threading.Event:
        return self._cancels.setdefault(kind, threading.Event())

    def _release(self, kind: str) -> None:
        if self._reserved == kind:
            self._reserved = None
