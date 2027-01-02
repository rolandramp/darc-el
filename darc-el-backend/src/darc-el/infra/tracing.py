"""Langfuse tracing of chat and OCR calls: optional, and on only when LANGFUSE_PUBLIC_KEY,
LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL are all set.

This is the only module that imports `langfuse`, and it does so lazily: a backend without the
variables never loads the SDK, and builds exactly the clients it always has.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .version import backend_version

logger = logging.getLogger(__name__)

ENV_VARS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")

# Set in the OpenTelemetry context of a `trace_scope` block.
_IN_TRACE = "darc-el-in-trace"

# Clients are built from request handlers and worker threads alike.
_lock = threading.Lock()
_langfuse: Any | None = None
_setup_failed = False
_scope_failure_logged = False
_openai_failure_logged = False

# One thread copies prompts at a time. Langfuse numbers versions in the order it gets them.
_prompts_lock = threading.Lock()
# The versions this process has found in Langfuse or copied there: name, number and text hash.
_copied_prompts: set[tuple[str, int, str]] = set()
# Seconds to wait for Langfuse in one request about prompts: an Analysis Run waits with it.
PROMPT_TIMEOUT_S = 3
# Seconds after which an Analysis Run sends no further such request; the next run carries on.
PROMPT_COPY_LIMIT_S = 10
# Seconds to wait for Langfuse in one request with scores: a Benchmark waits with it.
SCORES_TIMEOUT_S = 3
# Seconds after which a Benchmark sends no further such request.
SCORES_LIMIT_S = 10
# About 130 kB; Langfuse takes up to 1 MB in one request.
SCORES_PER_REQUEST = 500
# How many missing versions at the start of a history Langfuse gets a placeholder for: a history
# can start at any number, and each placeholder takes a request.
MAX_PLACEHOLDERS = 20
# The HTTP statuses that, for a version to copy, are about that version and not about Langfuse.
_INVALID_PROMPT = (400, 413, 422)


def tracing_enabled() -> bool:
    """True only when all three LANGFUSE_* variables are set and non-empty."""
    return all(os.environ.get(name, "").strip() for name in ENV_VARS)


def calls_are_traced() -> bool:
    """True when chat calls made now would land in a Langfuse Trace: tracing is enabled, the
    Langfuse client that `trace_scope` opens Traces with is set up, and
    `openai_client(..., traced=True)` gives Langfuse's traced client. `trace_scope` opens a
    Trace only when this is true, so a Trace id and a run recorded as traced go together, unless
    the SDK's own switches keep the Trace from being recorded: then it has no id.

    Unlike `tracing_enabled()`, which looks only at the LANGFUSE_* variables, this sets the
    client up (once) and checks that it worked. `tracing_active()` is something else again: the
    context manager that starts and stops tracing around a command."""
    return (
        tracing_enabled() and _langfuse_client() is not None and _traced_client_class() is not None
    )


def openai_client(base_url: str, api_key: str, *, traced: bool, client_retries: bool = True) -> Any:
    """An OpenAI client for base_url: Langfuse's drop-in client when traced and tracing is on,
    plain `openai.OpenAI` otherwise (and when the SDK can't be set up). `client_retries=False`
    turns the client's own retries off, for chat calls: PropertyAsker decides what to retry."""
    options: dict[str, Any] = {} if client_retries else {"max_retries": 0}
    if traced and tracing_enabled():
        traced_class = _traced_client_class()
        if traced_class is not None:
            return traced_class(base_url=base_url, api_key=api_key, **options)
    from openai import OpenAI  # type: ignore[import-not-found]

    return OpenAI(base_url=base_url, api_key=api_key, **options)


def _traced_client_class() -> Any | None:
    if _langfuse_client() is None:
        return None
    try:
        # Importing it patches `openai` for every client, so the Langfuse client, with its
        # embedding filter, must exist first: the integration's get_client() then reuses it.
        from langfuse.openai import OpenAI  # type: ignore[import-not-found]

        return OpenAI
    except Exception:
        global _openai_failure_logged
        with _lock:
            first = not _openai_failure_logged
            _openai_failure_logged = True
        if first:
            logger.warning("Langfuse's OpenAI client could not be loaded: calls go untraced")
        return None


def _langfuse_client() -> Any | None:
    """The one Langfuse client, set up on first use from the LANGFUSE_* variables. None when
    it can't be set up: that is logged once, and not tried again."""
    global _langfuse, _setup_failed
    with _lock:
        if _langfuse is None and not _setup_failed:
            try:
                from langfuse import Langfuse  # type: ignore[import-not-found]

                _langfuse = Langfuse(should_export_span=_export_span, release=backend_version())
            except Exception:
                _setup_failed = True
                logger.warning(
                    "Langfuse tracing could not be set up: calls go untraced", exc_info=True
                )
        return _langfuse


def _export_span(span: Any) -> bool:
    """The SDK's default export filter, less embedding calls: they are never traced."""
    from langfuse import (  # type: ignore[import-not-found]
        LangfuseOtelSpanAttributes,
        is_default_export_span,
    )

    attributes = span.attributes or {}
    if attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_TYPE) == "embedding":
        return False
    return is_default_export_span(span)


def start_tracing() -> None:
    """At startup: set up the Langfuse client and check its keys. When Langfuse doesn't answer,
    log one warning and keep tracing; the SDK drops what it can't send. Never raises."""
    if not tracing_enabled():
        return
    client = _langfuse_client()
    if client is None:
        return
    try:
        reachable = bool(client.auth_check())
    except Exception:
        reachable = False
    if not reachable:
        logger.warning(
            "Langfuse at %s is unreachable or refused the keys: traces may be dropped",
            os.environ.get("LANGFUSE_BASE_URL", "").strip(),
        )


def stop_tracing() -> None:
    """At shutdown: send what is still queued. Never raises."""
    with _lock:
        client = _langfuse
    if client is None:
        return
    try:
        client.flush()
        client.shutdown()
    except Exception:
        logger.warning("Langfuse could not flush its traces at shutdown", exc_info=True)


@contextmanager
def tracing_active() -> Generator[None]:
    """Tracing started for the duration of a command, and stopped after it even when it fails."""
    start_tracing()
    try:
        yield
    finally:
        stop_tracing()


class OpenObservation:
    """What a `trace_scope` or `trace_step` block runs in: the Trace, or a step in it. `id` is the
    Trace's id in both cases. When nothing was opened or recorded, it is None and `set_output` does nothing."""

    def __init__(self, observation: Any | None = None) -> None:
        self._observation = observation
        self.id: str | None = getattr(observation, "trace_id", None) or None

    def set_output(self, output: Any) -> None:
        """Record `output` (JSON data) as the result of the Trace or step. A failure to do so is logged once
        and never reaches the caller."""
        if self._observation is None:
            return
        try:
            self._observation.update(output=output)
        except Exception:
            _scope_failed()


@contextmanager
def trace_scope(
    name: str,
    *,
    input: Any | None = None,
    version: str | None = None,
    session_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] = (),
    prompt: PromptLink | None = None,
) -> Generator[OpenObservation]:
    """One Langfuse Trace named `name` for every traced call made inside the block, in the
    Session `session_id` when one is given, carrying `input` (JSON data), `version`, `metadata`
    and `tags`. Its calls are linked to `prompt`, one of the links `link_prompts` gives. The block gets
    the Trace, to read its id and set its output.

    The Trace is always a new one, never nested under a span already current. Open it in the
    thread that makes the calls: the Trace follows the thread's context. With tracing off, or
    when calls aren't traced (see `calls_are_traced`), it does nothing. A failure to open or
    close the Trace is logged once and never reaches the caller. An error raised by the block
    marks the Trace as an error, with its message, and is passed on unchanged.
    """
    client = _langfuse_client() if calls_are_traced() else None
    if client is None:
        yield OpenObservation()
        return

    def open_trace(scope: ExitStack) -> OpenObservation:
        from langfuse import propagate_attributes  # type: ignore[import-not-found]
        from opentelemetry import context as otel_context

        # A Trace is a root: start from an empty context, or the observation nests under any
        # span the caller inherited, such as FastAPI's request span, which a Background
        # Operation's worker thread carries. Every Document would then share that one trace.
        own = otel_context.set_value(_IN_TRACE, True, otel_context.Context())
        scope.callback(otel_context.detach, otel_context.attach(own))
        observation = scope.enter_context(
            client.start_as_current_observation(name=name, as_type="span", input=input)
        )
        scope.enter_context(
            propagate_attributes(
                session_id=session_id,
                version=version,
                metadata=_sdk_metadata(metadata or {}),
                tags=list(tags),
                trace_name=name,
                prompt=prompt,
            )
        )
        return _if_recorded(observation)

    with _opened(open_trace) as opened:
        yield opened


@contextmanager
def trace_step(
    name: str, kind: str, *, input: Any | None = None, metadata: Mapping[str, Any] | None = None
) -> Generator[OpenObservation]:
    """A step `name` of the observation type `kind` (Langfuse's, such as "retriever") in the Trace
    now open, around the block, with `input` and `metadata` (JSON data). The block gets it to set
    its output. An error raised by the block marks the step as an error, and is passed on
    unchanged. A failure to open or close the step is logged once and never reaches the caller.
    Without an open Trace, or when calls aren't traced, it does nothing."""
    client = _langfuse_client() if calls_are_traced() and _in_trace() else None
    if client is None:
        yield OpenObservation()
        return

    def open_step(scope: ExitStack) -> OpenObservation:
        return _if_recorded(
            scope.enter_context(
                client.start_as_current_observation(
                    name=name, as_type=kind, input=input, metadata=_sdk_metadata(metadata or {})
                )
            )
        )

    with _opened(open_step) as opened:
        yield opened


def _if_recorded(observation: Any) -> OpenObservation:
    """The observation just opened, or none when the SDK's own switches, such as
    LANGFUSE_SAMPLE_RATE, leave it unrecorded: its id would lead nowhere."""
    from opentelemetry import trace as otel_trace

    return OpenObservation(observation if otel_trace.get_current_span().is_recording() else None)


def _in_trace() -> bool:
    """Whether a `trace_scope` is open here. A current span doesn't tell: it can be the server's."""
    from opentelemetry import context as otel_context

    return bool(otel_context.get_value(_IN_TRACE))


@contextmanager
def _opened(open_in: Callable[[ExitStack], OpenObservation]) -> Generator[OpenObservation]:
    """Run the block in what `open_in` opens on the ExitStack it is given. A failure to open or
    close it is logged once and never reaches the caller. An error raised by the block marks it
    as an error and is passed on unchanged."""
    scope = ExitStack()
    opened = OpenObservation()
    try:
        opened = open_in(scope)
    except Exception:
        _scope_failed()
        _close_scope(scope, None)
        scope = ExitStack()
    try:
        yield opened
    except BaseException as error:
        _close_scope(scope, error)
        raise
    _close_scope(scope, None)


def call_labels(name: str, metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Extra arguments for `chat.completions.create` that name a traced call and give it `metadata`
    (JSON data). Langfuse's client keeps them to itself. Empty when calls aren't traced: the plain
    client refuses `name` and sends `metadata` to the Provider."""
    return {"name": name, "metadata": dict(metadata)} if calls_are_traced() else {}


def trace_warning(name: str, reason: str, metadata: Mapping[str, Any]) -> None:
    """Add an event `name` of level WARNING to the Trace now open, with `reason` as its message.
    Does nothing when calls aren't traced. A failure is logged once and never reaches the caller."""
    client = _langfuse_client() if calls_are_traced() else None
    if client is None:
        return
    try:
        client.create_event(
            name=name, level="WARNING", status_message=reason, metadata=_sdk_metadata(metadata)
        )
    except Exception:
        _scope_failed()


@dataclass(frozen=True)
class TraceScore:
    """The score `name` of a Trace: boolean for a bool, otherwise numeric. `timestamp` is ISO text."""

    trace_id: str
    name: str
    value: bool | float
    timestamp: str


def send_scores(scores: Iterable[TraceScore]) -> None:
    """Send the scores to Langfuse and wait until it has them. Sent again, a score replaces the one
    before, as long as its timestamp has the same date: Langfuse compares that, the name and the id.

    Not by the SDK's `create_score`: its queue tries every 15 scores three times, and a command
    waits for all of them before it exits. Here the first failed request is the last, and none is
    sent once SCORES_LIMIT_S is over. One warning says that scores are missing. Never raises. Does
    nothing with tracing off, and then doesn't iterate `scores` either."""
    client = _langfuse_client() if tracing_enabled() and _sdk_switched_on() else None
    if client is None:
        return
    failure: Exception | None = None
    requests: list[Any] = []
    for score in scores:
        try:
            requests.append(_score_request(score))
        except Exception as error:
            failure = error
    try:
        _post_scores(client, requests)
    except Exception as error:
        failure = error
    if failure is not None:
        logger.warning("Langfuse did not get all scores: %s", _reason(failure))


def _sdk_switched_on() -> bool:
    """False when the SDK's own switch turns tracing off: its API client doesn't look at it."""
    return os.environ.get("LANGFUSE_TRACING_ENABLED", "").strip().lower() != "false"


def _score_request(score: TraceScore) -> Any:
    from langfuse.api import CreateScoreRequest

    return CreateScoreRequest(
        id=f"{score.trace_id}-{score.name}",
        trace_id=score.trace_id,
        name=score.name,
        value=float(score.value),
        data_type="BOOLEAN" if isinstance(score.value, bool) else "NUMERIC",
        timestamp=datetime.fromisoformat(score.timestamp),
        # Where the SDK puts the Traces. Left out, it would be sent as null.
        environment=os.environ.get("LANGFUSE_TRACING_ENVIRONMENT") or "default",
    )


def _post_scores(client: Any, requests: Sequence[Any]) -> None:
    """Send them in as many requests as needed. Raises when one fails, when the time is up, or, at
    the end, when Langfuse rejected some of them."""
    # In a new order every time: when the time is never enough for all, sending them again reaches
    # others, and after some repeats all of them.
    requests = random.sample(requests, len(requests))
    rejected = 0
    reasons: list[str] = []
    deadline = time.monotonic() + SCORES_LIMIT_S
    for start in range(0, len(requests), SCORES_PER_REQUEST):
        if time.monotonic() > deadline:
            raise TimeoutError(f"no time left after {SCORES_LIMIT_S} s")
        answer = client.api.scores.create(
            request=requests[start : start + SCORES_PER_REQUEST],
            request_options={"timeout_in_seconds": SCORES_TIMEOUT_S, "max_retries": 0},
        )
        rejected += getattr(answer, "rejected", 0)
        reasons += [error.message for error in getattr(answer, "errors", [])]
    if rejected:
        raise ValueError(f"{rejected} rejected: {', '.join(reasons[:1])}")


# The name and version of a Langfuse prompt, as the SDK takes it to link calls.
PromptLink = Mapping[str, Any]


@dataclass(frozen=True)
class PromptCopy:
    """One version of a prompt, as Langfuse is to hold it. `text_hash` tells whether a version
    there is this one; `tag` names it in a warning. Both are kept in the prompt's config, with
    `config` (JSON data)."""

    number: int
    tag: str
    text_hash: str
    messages: Sequence[Mapping[str, str]]
    config: Mapping[str, Any]


def link_prompts(prompts: Mapping[str, Sequence[PromptCopy]]) -> dict[str, PromptLink]:
    """The links to the last of the versions given for each prompt name, lowest number first. What
    Langfuse lacks up to that version is copied there first: it resolves a link when it receives
    the call.

    A name is left out, with a warning, when Langfuse doesn't have or give that version our number
    and text, or finds one of its versions invalid. When Langfuse can't be reached or fails, or
    PROMPT_COPY_LIMIT_S is over, it isn't asked again: one warning names all that are left out for
    it, and a later call carries on from there. Never raises. Empty when calls aren't traced."""
    client = _langfuse_client() if calls_are_traced() else None
    if client is None:
        return {}
    used = {name: versions[-1] for name, versions in prompts.items()}
    keys = {name: (name, copy.number, copy.text_hash) for name, copy in used.items()}
    unknown = [name for name, key in keys.items() if key not in _copied_prompts]
    if unknown:  # otherwise there is no need to wait for a thread that is copying
        failure: Exception | None = None
        left_out: list[str] = []
        deadline = time.monotonic() + PROMPT_COPY_LIMIT_S  # waiting for another thread counts
        with _prompts_lock:
            for name in unknown:
                if keys[name] in _copied_prompts:  # by that thread
                    continue
                if failure is not None:
                    left_out.append(name)
                    continue
                try:
                    if _ensure_copied(client, name, prompts[name], deadline):
                        _copied_prompts.add(keys[name])
                except _PromptRefused as error:
                    _warn_unlinked([name], error)
                except Exception as error:
                    failure = error
                    left_out.append(name)
        if failure is not None:
            _warn_unlinked(left_out, failure)
    return {
        name: {"name": name, "version": copy.number}
        for name, copy in used.items()
        if keys[name] in _copied_prompts
    }


class _PromptRefused(Exception):
    """Langfuse finds one version to copy invalid. That says nothing about the other prompts."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def _reason(error: Exception) -> str:
    """Why a request to Langfuse failed, for a warning."""
    status = getattr(error, "status_code", None)
    if status is None:
        return str(error) or type(error).__name__
    # Not the text of the SDK's HTTP errors: it starts with every response header.
    if status >= 400:
        return f"HTTP {status}"
    return f"HTTP {status} with an answer that is not Langfuse's"


def _warn_unlinked(names: Sequence[str], error: Exception) -> None:
    logger.warning(
        "Langfuse's prompts could not be read or written, so calls for %s are not linked to their "
        "prompt: %s",
        ", ".join(names),
        _reason(error),
    )


def _ensure_copied(client: Any, name: str, versions: Sequence[PromptCopy], deadline: float) -> bool:
    """Whether Langfuse holds the last of `versions`, after copying what it lacks. Logs why not."""
    used = versions[-1]
    stored = _stored_prompt(client, name, deadline, version=used.number)
    if stored is None:
        stored = _copy_missing(client, name, versions, deadline)
    if (
        stored is not None
        and stored.version == used.number
        and _config(stored).get("text_hash") == used.text_hash
    ):
        return True
    logger.warning(
        "Calls for %s are not linked to their prompt: the Prompt Set Version used is %s, but "
        "Langfuse has %s",
        name,
        used.tag,
        "no version of it"
        if stored is None
        else f"version {stored.version} ({_config(stored).get('tag', 'not copied from here')})",
    )
    return False


def _copy_missing(
    client: Any, name: str, versions: Sequence[PromptCopy], deadline: float
) -> Any | None:
    """Copy the versions after Langfuse's latest one, in order, and return the latest there is then
    (None: there is none). Langfuse numbers from 1, so numbers missing before our first version get
    a placeholder. Copies nothing when those are more than MAX_PLACEHOLDERS."""
    from langfuse.api import (  # type: ignore[import-not-found]
        CreateChatPromptRequest,
        CreateChatPromptType,
    )

    latest = _stored_prompt(client, name, deadline, label="latest")
    number = latest.version if latest is not None else 0
    missing = [version for version in versions if version.number > number]
    gap = range(number + 1, missing[0].number if missing else 0)
    if len(gap) > MAX_PLACEHOLDERS:
        return latest
    for version in [*map(_placeholder, gap), *missing]:
        try:
            latest = client.api.prompts.create(
                request=CreateChatPromptRequest(
                    name=name,
                    type=CreateChatPromptType.CHAT,
                    prompt=[dict(message) for message in version.messages],
                    config={"tag": version.tag, "text_hash": version.text_hash, **version.config},
                ),
                request_options=_request_options(deadline),
            )
        except Exception as error:
            status = getattr(error, "status_code", None)
            if status in _INVALID_PROMPT:
                raise _PromptRefused(status) from error
            raise
        if latest.version != version.number:
            break  # something else added a version meanwhile
    return latest


def _placeholder(number: int) -> PromptCopy:
    """Takes up `number` in Langfuse. Without a text hash, no call is ever linked to it."""
    message = f"Placeholder: version {number} of this Prompt Set is not stored in DARC-EL."
    return PromptCopy(
        number=number,
        tag="placeholder",
        text_hash="",
        messages=[{"role": "system", "content": message}],
        config={"placeholder": True},
    )


def _stored_prompt(client: Any, name: str, deadline: float, **which: Any) -> Any | None:
    """A version of a prompt in Langfuse, or None. Not by the SDK's `get_prompt`, which repeats a
    failed request and logs a missing version as a warning."""
    from langfuse.api import NotFoundError  # type: ignore[import-not-found]

    try:
        return client.api.prompts.get(
            quote(name, safe=""),
            **which,
            request_options=_request_options(deadline),
        )
    except NotFoundError:
        return None


def _request_options(deadline: float) -> dict[str, Any]:
    """The SDK's options for one request about prompts. TimeoutError when `deadline`, a time of
    `time.monotonic`, is over. The timeout is for each wait, not for an answer that trickles in."""
    if time.monotonic() > deadline:
        raise TimeoutError(f"no time left after {PROMPT_COPY_LIMIT_S} s, a later run goes on")
    return {"timeout_in_seconds": PROMPT_TIMEOUT_S, "max_retries": 0}


def _config(stored: Any) -> Mapping[str, Any]:
    """The config of a prompt in Langfuse: any JSON value, when it was not copied from here."""
    return stored.config if isinstance(stored.config, dict) else {}


def _close_scope(scope: ExitStack, error: BaseException | None) -> None:
    try:
        if error is None:
            scope.close()
        else:
            scope.__exit__(type(error), error, error.__traceback__)
    except Exception as closing_error:
        if closing_error is not error:
            _scope_failed()


def _scope_failed() -> None:
    global _scope_failure_logged
    with _lock:
        if _scope_failure_logged:
            return
        _scope_failure_logged = True
    logger.warning(
        "A Langfuse Trace could not be opened, written to or closed: it may be incomplete",
        exc_info=True,
    )


def _sdk_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Metadata as the SDK takes it: JSON scalar values, which it encodes itself. The SDK drops
    None, so "not sent" is the string "null"; it also drops a value over 200 characters."""
    flat: dict[str, Any] = {}
    for name, value in metadata.items():
        if value is None:
            flat[name] = "null"
        elif isinstance(value, Enum):
            flat[name] = value.value
        elif isinstance(value, (str, bool, int, float)):
            flat[name] = value
        else:
            flat[name] = str(value)
    return flat


# The SDK takes these for Traces when its client is set up, `send_scores` for each score.
SDK_ENV_VARS = ("LANGFUSE_TRACING_ENABLED", "LANGFUSE_TRACING_ENVIRONMENT")
LINK_ENV_VARS = ("LANGFUSE_UI_URL", "LANGFUSE_PROJECT_ID")


def session_url(session_id: str) -> str | None:
    """The Langfuse page of a Session, or None when the links aren't configured."""
    return _project_url("sessions", session_id)


def trace_url(trace_id: str | None) -> str | None:
    """The Langfuse page of a Trace, or None without a Trace or when the links aren't configured."""
    return _project_url("traces", trace_id) if trace_id else None


def _project_url(kind: str, item_id: str) -> str | None:
    # Links need only a browser URL and the project id, not the tracing keys: a run traced
    # earlier stays linkable after tracing is turned off. LANGFUSE_UI_URL falls back to
    # LANGFUSE_BASE_URL, which inside compose a browser can't open, so compose sets it.
    ui_url = (
        os.environ.get("LANGFUSE_UI_URL", "").strip()
        or os.environ.get("LANGFUSE_BASE_URL", "").strip()
    ).rstrip("/")
    project_id = os.environ.get("LANGFUSE_PROJECT_ID", "").strip()
    if not ui_url or not project_id:
        return None
    return f"{ui_url}/project/{quote(project_id, safe='')}/{kind}/{quote(item_id, safe='')}"


def load_tracing_env(dotenv_path: Path) -> None:
    """Take the three LANGFUSE_* tracing variables, the two link variables and the SDK's own
    switches from a .env file, for the CLIs, which don't load .env as the server does. Any other variable in it, and any
    of these already set (even empty), is left alone."""
    from dotenv import dotenv_values

    values = dotenv_values(dotenv_path) if dotenv_path.is_file() else {}
    for name in (*ENV_VARS, *LINK_ENV_VARS, *SDK_ENV_VARS):
        value = values.get(name)
        if value is not None and name not in os.environ:
            os.environ[name] = value
