"""Langfuse tracing of chat and OCR calls: optional, and on only when LANGFUSE_PUBLIC_KEY,
LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL are all set.

This is the only module that imports `langfuse`, and it does so lazily: a backend without the
variables never loads the SDK, and builds exactly the clients it always has.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import quote

logger = logging.getLogger(__name__)

ENV_VARS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")

# Clients are built from request handlers and worker threads alike.
_lock = threading.Lock()
_langfuse: Any | None = None
_setup_failed = False
_scope_failure_logged = False
_openai_failure_logged = False


def tracing_enabled() -> bool:
    """True only when all three LANGFUSE_* variables are set and non-empty."""
    return all(os.environ.get(name, "").strip() for name in ENV_VARS)


def calls_are_traced() -> bool:
    """True when chat calls made now would land in a Langfuse Trace: tracing is enabled, the
    Langfuse client that `trace_scope` opens Traces with is set up, and
    `openai_client(..., traced=True)` gives Langfuse's traced client. `trace_scope` opens a
    Trace only when this is true, so a Trace id and a run recorded as traced go together.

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

                _langfuse = Langfuse(should_export_span=_export_span)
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
def tracing_active() -> Iterator[None]:
    """Tracing started for the duration of a command, and stopped after it even when it fails."""
    start_tracing()
    try:
        yield
    finally:
        stop_tracing()


@contextmanager
def trace_scope(
    name: str,
    *,
    session_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] = (),
) -> Iterator[str | None]:
    """One Langfuse Trace named `name` for every traced call made inside the block, in the
    Session `session_id` when one is given, carrying `metadata` and `tags`. The block gets the
    Trace's id, or None when no Trace was opened.

    The Trace is always a new one, never nested under a span already current. Open it in the
    thread that makes the calls: the Trace follows the thread's context. With tracing off, or
    when calls aren't traced (see `calls_are_traced`), it does nothing. A failure to open or
    close the Trace is logged once and never reaches the caller; an error raised by the block is passed on unchanged.
    """
    client = _langfuse_client() if calls_are_traced() else None
    if client is None:
        yield None
        return
    scope = ExitStack()
    trace_id: str | None = None
    try:
        from langfuse import propagate_attributes  # type: ignore[import-not-found]
        from opentelemetry import context as otel_context

        # A Trace is a root: start from an empty context, or the observation nests under any
        # span the caller inherited, such as FastAPI's request span, which a Background
        # Operation's worker thread carries. Every Document would then share that one trace.
        scope.callback(otel_context.detach, otel_context.attach(otel_context.Context()))
        observation = scope.enter_context(
            client.start_as_current_observation(name=name, as_type="span")
        )
        scope.enter_context(
            propagate_attributes(
                session_id=session_id,
                metadata=_flatten_metadata(metadata or {}),
                tags=list(tags),
                trace_name=name,
            )
        )
        trace_id = getattr(observation, "trace_id", None) or None
    except Exception:
        _scope_failed()
        _close_scope(scope, None)
        scope = ExitStack()
    try:
        yield trace_id
    except BaseException as error:
        _close_scope(scope, error)
        raise
    _close_scope(scope, None)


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
        "A Langfuse Trace could not be opened or closed: its calls may go ungrouped", exc_info=True
    )


def _flatten_metadata(metadata: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Metadata as the SDK takes it: flat, with JSON scalar values it encodes itself. The SDK
    drops None, so "not sent" is the string "null"; a nested mapping becomes `key.subkey`
    entries, so no value nears the SDK's 200-character limit."""
    flat: dict[str, Any] = {}
    for key, value in metadata.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten_metadata(value, f"{name}."))
        elif value is None:
            flat[name] = "null"
        elif isinstance(value, Enum):
            flat[name] = value.value
        elif isinstance(value, (str, bool, int, float)):
            flat[name] = value
        else:
            flat[name] = str(value)
    return flat


LINK_ENV_VARS = ("LANGFUSE_UI_URL", "LANGFUSE_PROJECT_ID")


def session_url(session_id: str) -> str | None:
    """The Langfuse page of a Session, or None when the links aren't configured."""
    return _project_url("sessions", session_id)


def trace_url(trace_id: str) -> str | None:
    """The Langfuse page of a Trace, or None when the links aren't configured."""
    return _project_url("traces", trace_id)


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


class TracingUnavailable(RuntimeError):
    """Langfuse can't be asked: the tracing keys are missing, or it is unreachable or refuses
    them."""


@dataclass(frozen=True)
class TraceRef:
    """One Trace of a Session, as Langfuse lists it, with the value its metadata holds under
    the key the caller asked for (None when it holds none)."""

    id: str
    name: str
    timestamp: datetime
    metadata_value: str | None


def check_reachable() -> None:
    """Raise TracingUnavailable unless the tracing keys are set and Langfuse accepts them."""
    client = _reachable_client()
    try:
        accepted = bool(client.auth_check())
    except Exception as error:
        raise _unavailable() from error
    if not accepted:
        raise _unavailable()


def session_traces(session_id: str, name: str, metadata_key: str) -> list[TraceRef]:
    """The Traces named `name` of a Session, every page of them, each with the value of its
    metadata under `metadata_key`. Raises TracingUnavailable when Langfuse can't be asked."""
    client = _reachable_client()
    # A Trace is read through its root observation, which carries the Trace's metadata.
    traces: dict[str, TraceRef] = {}
    try:
        for page in client.iter_observation_pages(
            session_id=session_id,
            name=name,
            is_root_observation=True,
            fields="core,basic,metadata",
            limit=1000,
        ):
            for row in page.data:
                value = (row.metadata or {}).get(metadata_key)
                traces.setdefault(  # rows are not deduplicated
                    row.trace_id,
                    TraceRef(
                        id=row.trace_id,
                        name=row.name,
                        timestamp=row.start_time,
                        metadata_value=(
                            value if isinstance(value, str) and value != "null" else None
                        ),
                    ),
                )
    except Exception as error:
        raise _unavailable() from error
    return list(traces.values())


def _reachable_client() -> Any:
    if not tracing_enabled():
        raise TracingUnavailable(f"Langfuse can't be asked: set {', '.join(ENV_VARS)}")
    client = _langfuse_client()
    if client is None:
        raise TracingUnavailable("Langfuse can't be asked: its client could not be set up")
    return client


def _unavailable() -> TracingUnavailable:
    return TracingUnavailable(
        f"Langfuse at {os.environ.get('LANGFUSE_BASE_URL', '').strip()} is unreachable or "
        "refused the keys"
    )


def load_tracing_env(dotenv_path: Path) -> None:
    """Take the three LANGFUSE_* tracing variables and the two link variables from a .env file,
    for the CLIs, which don't load .env as the server does. Any other variable in it, and any
    of these already set (even empty), is left alone."""
    from dotenv import dotenv_values

    values = dotenv_values(dotenv_path) if dotenv_path.is_file() else {}
    for name in (*ENV_VARS, *LINK_ENV_VARS):
        value = values.get(name)
        if value is not None and name not in os.environ:
            os.environ[name] = value
