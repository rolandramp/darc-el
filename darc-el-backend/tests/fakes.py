"""Test doubles shared by the Property Analysis tests."""

from __future__ import annotations

import json
import sys
import threading
import uuid
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx2
import openai
from ground_truth import InMemoryGroundTruthStore
from indexing import ChunkSet, ChunkVersion, ChunkVersions
from infra.tracing import TraceScore

# Model Parameters for tests, as a registry entry would give them.
CHAT_PARAMETERS: dict[str, Any] = {
    "temperature": 0.0,
    "max_tokens": 2048,
    "use_json_schema": True,
    "top_p": None,
    "reasoning_effort": None,
    "seed": None,
    "presence_penalty": None,
    "top_k": None,
    "request_timeout": 600,
}
OCR_PARAMETERS: dict[str, Any] = {
    "temperature": 0.0,
    "max_tokens": 16384,
    "request_timeout": 600,
}


# The Chunk versions of a test Workspace: today's windows, as config/chunking.yaml ships them.
WINDOW = ChunkVersion(
    name="window-1200-150", cutter="window", size=1200, overlap=150, cleanup=False, context=False
)
CHUNK_VERSIONS = ChunkVersions(default=WINDOW.name, versions={WINDOW.name: WINDOW})
# With a second version to choose, which cuts smaller Chunks.
SMALL = WINDOW.model_copy(update={"name": "small", "size": 600})
TWO_CHUNK_VERSIONS = ChunkVersions(
    default=WINDOW.name, versions={WINDOW.name: WINDOW, SMALL.name: SMALL}
)
# The default version's Chunks as embedded by the tests' `FakeEmbedder`.
WINDOW_SET = ChunkSet(version=WINDOW, embedding_model="fake-embed")


class FakeChatClient:
    """OpenAI-compatible client whose replies come from `reply(messages, call_number)`.

    A reply is the content (a str or JSON-able value), a (content, finish_reason) tuple,
    or an exception to raise."""

    def __init__(self, reply: Callable[[list[dict[str, str]], int], Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **payload: Any) -> dict[str, Any]:
        self.calls.append(payload)
        content = self._reply(payload["messages"], len(self.calls))
        if isinstance(content, Exception):
            raise content
        finish_reason = "stop"
        if isinstance(content, tuple):
            content, finish_reason = content
        if content is not None and not isinstance(content, str):
            content = json.dumps(content)
        return {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}


def _client_error(error_class: type, cause: Exception) -> Exception:
    """An error as the OpenAI client raises it: its own class, with the transport's as cause."""
    error = error_class(request=httpx2.Request("POST", "http://provider.invalid/v1"))
    error.__cause__ = cause
    return error


def answer_timeout() -> Exception:
    return _client_error(openai.APITimeoutError, httpx2.ReadTimeout("slow"))


def connect_timeout() -> Exception:
    return _client_error(openai.APITimeoutError, httpx2.ConnectTimeout("no route"))


def unreachable() -> Exception:
    return _client_error(openai.APIConnectionError, httpx2.ConnectError("refused"))


def last_passage(messages: list[dict[str, str]]) -> str:
    return messages[-1]["content"]


def markdown(pages: dict[int, str], stem: str = "10.1000_x") -> str:
    parts = ["---", f'source: "{stem}.pdf"', 'method: "ocr"', "---", "", f"# {stem}", ""]
    for number, text in pages.items():
        parts.extend([f"## Page {number}", "", text, ""])
    return "\n".join(parts)


class FakeModels:
    """The Workspace's models: a fixed chat client, and optionally an embedder and an OCR service."""

    def __init__(
        self,
        client: Any,
        embedder: Any | None = None,
        ocr: Any | None = None,
        default_model: str = "m",
    ) -> None:
        self.client = client
        self._embedder = embedder
        self._ocr = ocr
        self.default_model = default_model

    def asker(self, model: str | None) -> Any:
        from analysis import PropertyAsker

        return PropertyAsker(self.client, model or self.default_model, **CHAT_PARAMETERS, retries=0)

    def embedder(self) -> Any:
        if self._embedder is None:
            raise ValueError("No embedding model configured")
        return self._embedder

    def ocr(self) -> Any:
        if self._ocr is None:
            raise ValueError("No OCR model configured")
        return self._ocr


class InMemoryTextExtractionOutcomes:
    """Text Extraction Outcomes kept in a dict: (PDF file name, method value) -> outcome."""

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = {(o.source, o.method.value): o for o in outcomes}

    def last(self) -> dict[tuple[str, str], Any]:
        return dict(self.outcomes)

    def forget(self, source: str) -> None:
        self.outcomes = {key: o for key, o in self.outcomes.items() if key[0] != source}


class FixedChunkRecords:
    """Chunk records with fixed Indexing states, or an error when `states` is an exception."""

    def __init__(self, states: Any) -> None:
        self.states = states

    def index_states(self) -> Any:
        if isinstance(self.states, Exception):
            raise self.states
        return self.states

    def delete_document(self, doi: str) -> int:
        if isinstance(self.states, Exception):
            raise self.states
        return 0


class ClosingGroundTruth(InMemoryGroundTruthStore):
    """Counts how often it is closed; `error`, when set, is what reading it raises."""

    def __init__(self, **options):
        super().__init__(**options)
        self.closed = 0
        self.error = None

    def read_all(self):
        if self.error is not None:
            raise self.error
        return super().read_all()

    def close(self):
        self.closed += 1


class BrokenStorage:
    """Storage whose stores cannot be set up, like Neo4j being down."""

    def analysis_store(self) -> Any:
        raise RuntimeError("neo4j down")

    def chunk_store(self) -> Any:
        raise RuntimeError("neo4j down")

    def ground_truth_store(self) -> Any:
        raise RuntimeError("neo4j down")


def prompts_with_few_shot(dest: Any, doi: str) -> Any:
    """A copy of the shipped seed zip at `dest`, where every Activation Energy version's first
    few-shot example comes from `doi`."""
    import re

    from analysis.history_zip import read_history_file, write_history_zip
    from vocabulary import Property

    from tests.paths import SEED_ZIP

    versions = read_history_file(SEED_ZIP)
    for version in versions:
        if version.property is Property.ACTIVATION_ENERGY:
            version.text = re.sub(r"source_doi: \S+", f"source_doi: {doi}", version.text, count=1)
    dest.write_bytes(write_history_zip(versions))
    return dest


def config_prompt_sets() -> InMemoryPromptSetRepository:
    """An in-memory repository seeded from the shipped zip, as a fresh database is."""
    from tests.paths import SEED_ZIP

    return InMemoryPromptSetRepository(seed_zip=SEED_ZIP)


def config_prompt_set_map() -> dict[Any, Any]:
    """The shipped Prompt Sets by Property, as a fresh database seeds them."""
    return {version.property: version.prompt_set for version in config_prompt_sets().list_latest()}


def cli_workspace(**changes: Any) -> Any:
    """Patch the CLI's Workspace: built from the arguments as usual, then with `changes`."""
    from unittest.mock import patch

    import analyze_cli

    real = analyze_cli.workspace_from_args
    return patch.object(
        analyze_cli, "workspace_from_args", lambda args: real(args).replace(**changes)
    )


class RecordingOperation:
    """The operation interface a Background Operation's work reports through, recording what it
    is told: the merged status `fields`, every `updates` call, the `progress_items` and the
    `announcements`. `cancel_after` progress items, `cancelled()` starts returning True."""

    id = "op-recorded"

    def __init__(self, cancel_after: int | None = None) -> None:
        self.fields: dict[str, Any] = {}
        self.updates: list[dict[str, Any]] = []
        self.progress_items: list[dict[str, Any]] = []
        self.announcements: list[dict[str, Any]] = []
        self.cancel_after = cancel_after

    def update(self, **fields: Any) -> None:
        self.updates.append(fields)
        self.fields.update(fields)

    def progress(
        self, outcome: dict[str, Any], *, done: int, total: int | None, current: str
    ) -> None:
        self.progress_items.append(
            {"outcome": outcome, "done": done, "total": total, "current": current}
        )
        self.update(done=done, total=total, current=current)

    def announce(self, event: dict[str, Any]) -> None:
        self.announcements.append(event)

    def cancelled(self) -> bool:
        return self.cancel_after is not None and len(self.progress_items) >= self.cancel_after


def parameter_registry(**models):
    """A live registry whose clients are FakeChatClients answering 'not reported'."""
    from infra.llm import OpenAIClientService
    from infra.llm_registry import parse_registry

    raw = {
        "default_model": "chat-a",
        "default_embedding_model": "embed",
        "default_ocr_model": "ocr-a",
        "providers": {"local": {"base_url": "http://local:8080"}},
        "models": {
            "chat-a": {
                "provider": "local",
                "role": "chat",
                "parameters": {
                    "temperature": 0.3,
                    "max_tokens": 777,
                    "use_json_schema": False,
                    "top_p": 0.8,
                    "reasoning_effort": "high",
                    "seed": None,
                    "presence_penalty": None,
                    "top_k": None,
                    "request_timeout": 600,
                },
            },
            "chat-b": {
                "provider": "local",
                "role": "chat",
                "parameters": {
                    "temperature": 1.5,
                    "max_tokens": 99,
                    "use_json_schema": True,
                    "top_p": None,
                    "reasoning_effort": None,
                    "seed": None,
                    "presence_penalty": None,
                    "top_k": None,
                    "request_timeout": 600,
                },
            },
            "bare": {"provider": "local"},
            "embed": {"provider": "local", "role": "embedding"},
            "ocr-a": {
                "provider": "local",
                "role": "ocr",
                "parameters": {"temperature": 0.1, "max_tokens": 5000, "request_timeout": 42},
            },
        }
        | models,
    }
    clients = []

    def client(base_url, api_key):
        clients.append(FakeChatClient(lambda messages, n: {"reported": False, "values": []}))
        return clients[-1]

    return OpenAIClientService(registry_config=parse_registry(raw), client_factory=client), clients


@dataclass
class RecordedEvent:
    """One `tracing.trace_warning`."""

    name: str
    reason: str
    metadata: dict[str, Any]


@dataclass
class RecordedStep:
    """One `tracing.trace_step`, and what its block gets: `set_output`, as `tracing.OpenObservation`."""

    name: str
    kind: str
    input: Any
    metadata: dict[str, Any]
    calls_before: int  # how many calls the client had got when the step was over
    output: Any = None
    error: str | None = None  # of the exception that left the block: marks the step as an error

    def set_output(self, output: Any) -> None:
        self.output = output


@dataclass
class RecordedScope:
    """One scope, and what its block gets: `id` and `set_output`, as `tracing.OpenObservation`."""

    name: str
    session_id: str | None
    metadata: dict[str, Any]
    tags: list[str]
    thread: int = 0
    calls: list[dict[str, Any]] = field(default_factory=list)
    trace_id: str = ""
    input: Any = None
    version: str | None = None
    output: Any = None
    error: str | None = None  # of the exception that left the block: marks the Trace as an error

    @property
    def id(self) -> str:
        return self.trace_id

    def set_output(self, output: Any) -> None:
        self.output = output


class RecordingTraces:
    """Stands in for `infra.tracing.trace_scope`, `trace_step`, `trace_warning` and `send_scores`:
    records each scope it is given and, when told a client, the calls that client got while the scope was open.
    Each scope yields a new Trace id, kept on its RecordedScope with the output or the error of its block. `events`
    holds every event, `steps` every step and `scores` every score, whatever scope was open."""

    def __init__(self, client: Any | None = None) -> None:
        self.scopes: list[RecordedScope] = []
        self.events: list[RecordedEvent] = []
        self.steps: list[RecordedStep] = []
        self.scores: list[TraceScore] = []
        self._client = client

    @contextmanager
    def __call__(
        self,
        name: str,
        *,
        input: Any = None,
        version: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        tags: Sequence[str] = (),
        prompt: Any = None,
    ) -> Generator[RecordedScope]:
        scope = RecordedScope(
            name,
            session_id,
            dict(metadata or {}),
            list(tags),
            threading.get_ident(),
            trace_id=uuid.uuid4().hex,
            input=input,
            version=version,
        )
        self.scopes.append(scope)
        before = len(self._calls())
        try:
            yield scope
        except BaseException as error:
            scope.error = str(error)
            raise
        finally:
            scope.calls = self._calls()[before:]

    @contextmanager
    def step(
        self, name: str, kind: str, *, input: Any = None, metadata: dict[str, Any] | None = None
    ) -> Generator[RecordedStep]:
        step = RecordedStep(name, kind, input, dict(metadata or {}), calls_before=0)
        self.steps.append(step)
        try:
            yield step
        except BaseException as error:
            step.error = str(error)
            raise
        finally:
            step.calls_before = len(self._calls())

    def warning(self, name: str, reason: str, metadata: dict[str, Any]) -> None:
        self.events.append(RecordedEvent(name, reason, dict(metadata)))

    def send_scores(self, scores: Iterable[TraceScore]) -> None:
        self.scores.extend(scores)

    def _calls(self) -> list[Any]:
        if self._client is None:
            return []
        calls = getattr(self._client, "calls", None)
        if not isinstance(calls, list):  # a MagicMock client
            calls = self._client.chat.completions.create.call_args_list
        return list(calls)


def recording_traces(test: Any, client: Any | None = None) -> RecordingTraces:
    """For the rest of `test`, calls count as traced and `infra.tracing` records to a recorder."""
    from infra import tracing

    traces = RecordingTraces(client)
    for patcher in (
        patch.object(tracing, "trace_scope", traces),
        patch.object(tracing, "trace_step", traces.step),
        patch.object(tracing, "trace_warning", traces.warning),
        patch.object(tracing, "send_scores", traces.send_scores),
        patch.object(tracing, "calls_are_traced", lambda: True),
        # Would ask a Langfuse server; tests/test_prompt_links.py has one.
        patch.object(tracing, "link_prompts", lambda prompts: {}),
    ):
        patcher.start()
        test.addCleanup(patcher.stop)
    return traces


class JsonRequestHandler(BaseHTTPRequestHandler):
    """Base of a LocalServer's handlers: JSON in, JSON out, and nothing logged."""

    def body(self) -> Any:
        return json.loads(self.rfile.read(int(self.headers["Content-Length"])))

    def answer(self, status: int, body: Any) -> None:
        self.answer_raw(status, json.dumps(body).encode())

    def answer_raw(self, status: int, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        pass


class _QuietServer(ThreadingHTTPServer):
    """Prints nothing when a client has hung up, as one that timed out has: it would land in the
    output of whatever test runs by then."""

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


class LocalServer:
    """An HTTP server on this machine, at `url`, answering with `handler` until it is closed."""

    def __init__(self, handler: type[JsonRequestHandler]) -> None:
        self._server = _QuietServer(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def use_langfuse_server(test: Any, server: LocalServer) -> None:
    """For the rest of `test`, LANGFUSE_BASE_URL is this server, which is closed at the end."""
    test.addCleanup(server.close)
    env = patch.dict("os.environ", {"LANGFUSE_BASE_URL": server.url})
    env.start()
    test.addCleanup(env.stop)


class InMemoryPromptSetRepository:
    """The PromptSetRepository rules, kept in memory. With seed_zip, the first call gives
    every Property that has no version its history from there, as the Neo4j repository does."""

    def __init__(self, seed_zip: Any = None, versions: dict[Any, list[Any]] | None = None) -> None:
        self.seed_zip = seed_zip
        self.versions: dict[Any, list[Any]] = {} if versions is None else versions
        self._lock = threading.Lock()
        self._seeded = False

    def restarted(self, seed_zip: Any = None) -> InMemoryPromptSetRepository:
        """A new repository on the same stored versions, as after a restart."""
        return InMemoryPromptSetRepository(seed_zip=seed_zip, versions=self.versions)

    def ensure_seeded(self) -> None:
        from analysis.history_zip import read_seed
        from vocabulary import Property

        with self._lock:
            if self._seeded or self.seed_zip is None:
                return
            missing = [prop for prop in Property if not self.versions.get(prop)]
            self.versions.update(read_seed(self.seed_zip, missing))
            self._seeded = True

    def list_latest(self) -> list[Any]:
        from vocabulary import Property

        self.ensure_seeded()
        return [self.versions[prop][-1] for prop in Property if self.versions.get(prop)]

    def latest(self, prop: Any) -> Any:
        from analysis.prompt_sets import PromptSetNotFound

        self.ensure_seeded()
        if not self.versions.get(prop):
            raise PromptSetNotFound(prop)
        return self.versions[prop][-1]

    def history(self, prop: Any) -> list[Any]:
        self.ensure_seeded()
        return list(reversed(self.versions.get(prop, [])))

    def all_versions(self, *, seed: bool = True) -> list[Any]:
        from vocabulary import Property

        if seed:
            self.ensure_seeded()
        return [version for prop in Property for version in self.versions.get(prop, [])]

    def get(self, prop: Any, number: int) -> Any:
        from analysis.prompt_sets import PromptSetNotFound

        self.ensure_seeded()
        for version in self.versions.get(prop, []):
            if version.number == number:
                return version
        raise PromptSetNotFound(prop, number)

    def save(
        self, prop: Any, text: str, *, base_version: int | None = None, note: str | None = None
    ) -> Any:
        from analysis.prompt_sets import prepare_save

        text, prompt_set = prepare_save(prop, text)
        self.ensure_seeded()
        with self._lock:
            return self._write(prop, text, prompt_set, note, base_version)

    def import_versions(self, versions: Any) -> list[Any]:
        from analysis.prompt_sets import plan_import

        with self._lock:
            stored = {
                prop: {version.number: version.text for version in found}
                for prop, found in self.versions.items()
            }
            to_add, results = plan_import(stored, versions)
            for version in to_add:
                found = self.versions.setdefault(version.property, [])
                found.append(version)
                found.sort(key=lambda version: version.number)
            return results

    def _write(
        self, prop: Any, text: str, prompt_set: Any, note: str | None, base_version: int | None
    ) -> Any:
        from analysis.prompt_sets import SaveResult, check_base_version, new_version

        versions = self.versions.setdefault(prop, [])
        previous = versions[-1] if versions else None
        check_base_version(prop, previous.number if previous else None, base_version)
        if previous is not None and previous.text == text:
            return SaveResult(version=previous, created=False, previous=previous)
        number = previous.number + 1 if previous else 1
        version = new_version(prop, number, text, prompt_set, note)
        versions.append(version)
        return SaveResult(version=version, created=True, previous=previous)
